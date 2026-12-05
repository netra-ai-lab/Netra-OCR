# Usage reference

Everything the README's Usage section leaves out: the recognizer on its own, the full pipeline, detectors, decoders, models and devices, output formats, every option, the web app's settings and the standalone Hugging Face script.

## 1. Recognizer only

If you already have line crops from your own detector, layout engine or manual cropping, you don't need Netra-OCR's detectors. The recognizer takes an image (a path or a PIL `Image`, cropped to one text line) and returns the text.

```python
from netra_ocr.recognition import recognize, recognize_batch

text = recognize("line_crop.png")                                  # one crop, path or PIL.Image
texts = recognize_batch(my_line_crops, batch_size=4)               # many crops; the model stays loaded

text = recognize("line_crop.png", decoder="ar")                    # same text, plain greedy
text = recognize("line_crop.png", bundle="bundles/my-recognizer")  # your own exported model folder
```

Command line, one image, no detection step:

```bash
python -m netra_ocr.recognition --image line_crop.png --decoder ar
```

To bring your own detector, implement `netra_ocr.detectors.base.BaseTextDetector` (one method, `detect(image_path) -> list[DetectedLine]`) and pass its `DetectedLine.crop` values to `recognize_batch`. You don't need to register it in `DETECTOR_REGISTRY` or use `KhmerOCRPipeline` unless you want its output formatting and CLI.

## 2. Full pipeline

`KhmerOCRPipeline` detects text lines (and optionally logos) in a page image with one of the bundled detectors, recognises each crop, and writes the result in the format you choose.

```python
from netra_ocr.ocr_engine import KhmerOCRPipeline

pipeline = KhmerOCRPipeline(detector="yolo", conf=0.4)   # create once, reuse
result_text = pipeline.process_image(
    image_path="document.png",
    output_path="document.docx",   # the extension picks the format
    batch_size=4,
    save_debug=False,
)
```

```bash
netra_ocr --image scan.jpg --output result.txt                              # YOLO detector, plain text
netra_ocr --image scan.jpg --output result.txt --detector legacy --pad 4    # classic CV, needs the legacy extra
netra_ocr --image scan.jpg --output result.docx --detector yolo             # Word, logos embedded as images
netra_ocr --image scan.jpg --output result.json --detector yolo             # text + bounding box per line
netra_ocr --image scan.jpg --output result.txt --detector yolo --conf 0.4   # YOLO confidence threshold (default 0.25)
netra_ocr --image scan.jpg --output result.txt --detector tesseract --batch_size 32
netra_ocr --image scan.jpg --output result.txt --decoder ar                 # same text, plain greedy
netra_ocr --image scan.jpg --output result.txt --detector yolo --debug      # per-line .txt and logo .png in debug_<name>/
```

### Structured documents (layout analysis)

```python
from netra_ocr.ocr_engine import KhmerOCRPipeline
from netra_ocr.exporters import save_document

pipeline = KhmerOCRPipeline(detector="yolo", layout=True)
doc = pipeline.process_document("letter.pdf")               # images, multi-page TIFF or PDF ("pdf" extra)
for block in doc.blocks:                                    # heading / paragraph / table / figure / caption / ...
    print(block["type"], block.get("text") or block.get("rows"))
save_document(doc, "letter.docx")                           # .docx .html .md .json .txt
```

Command line: `netra_ocr --image letter.pdf --output letter.docx --layout`.

### Rebuilding the original page

Word output rebuilds each page as it looked, not just what it says. The
`netra_ocr.reconstruct` package measures from the scan:

- the paper size, from the scan's aspect ratio (A4, Letter, Legal), or exact for PDFs;
- each block's font (Muol titles, body face), size, weight and colour, by rendering
  the recognized text in candidate fonts and comparing it with the scan;
- line breaks, indents, centring, justification and the vertical spacing of every line;
- side-by-side blocks, such as a ministry letterhead opposite the kingdom motto;
- ruled tables from their drawn grid, even when the lines are faint: exact column
  widths and row heights, borders, the header row's own font, and each cell's text
  aligned as on the scan (barcodes in cells are kept as pictures, not read as text).
  A text line the detector ran across a column rule is cut at the rule and each
  cell read on its own;
- everything the models don't read (seals, signatures, ruled lines, ticks), cut out
  as transparent pictures and placed where they were. Long rules and page frames
  are thin pictures of their own, and a "figure" the layout model drew around text
  keeps only its picture, so no picture ever carries a whole page of text. Leftover
  edges of recognized letters are not cut out (they'd float on the editable text);
  underlines, list dashes and a seal's red over the text are.

The `.docx` keeps real, editable text. Pictures float behind the text at their
place on the page. Text is set in the standard Khmer Unicode fonts: Khmer OS Muol Light
for titles set in Muol, Khmer OS Siemreap for everything else. A block you edit is
re-flowed instead of keeping the scan's line breaks.

```python
pipeline = KhmerOCRPipeline(layout=True, reconstruct=True)  # measure while the full-quality page is in memory
doc = pipeline.process_document("letter.jpg")
save_document(doc, "letter.docx")                           # layout="original" (default)
save_document(doc, "letter-clean.docx", layout="reflow")    # a clean, re-flowed document instead
save_document(doc, "letter.docx", fonts="embed")            # embed the measuring fonts (Moul, Noto) instead
```

On the command line, `--layout` with a `.docx` output rebuilds the page. Use
`--docx-layout reflow` for the clean document and `--fonts embed` to embed the measuring fonts.
Measuring takes a few seconds per page on a CPU. Documents made without
`reconstruct=True` are measured when first exported, from their stored page images.
`python scripts/reconstruct_eval.py` rebuilds every sample in `test_images/` and writes
side-by-side sheets: scan, plan preview, and LibreOffice's rendering of the `.docx`
(`--server` measures from the stored page image, as the web app did before it measured pages
while reading them; documents from that version are still measured that way).

### Output formats

The output format follows the file extension:
- **`.txt` / `.md`:** plain UTF-8 text, one line per detected text line.
- **`.docx`:** a Word document, with text lines as paragraphs and detected logos as inline images. Needs the `docx` extra.
- **`.json`:** image size plus each line's text and bounding box, enough to rebuild the layout.

### Detectors

| Detector | Requires | Description |
| :--- | :--- | :--- |
| `yolo` (default) | nothing extra | YOLOv26s trained on Khmer documents. Detects text lines (class 0) and logos (class 1). Logos are embedded in `.docx` output; other formats get text only. Text boxes are widened to cover the full line. The model (~38 MB) downloads on first use, like the others (see below). |
| `tesseract` | `pip install "netra-ocr[tesseract]"` (adds OpenCV, SciPy, scikit-image) + the system Tesseract binary | Tesseract plus graph clustering. No extra model. |
| `legacy` | `pip install "netra-ocr[legacy]"` (adds OpenCV) | Classic computer vision: MSER, gradient analysis and multi-channel binarisation. Accepts `pad`. |

### Decoders

Both decoders share one model and vocabulary, so switching never changes the text.

| Decoder | Model folder | Notes |
| :--- | :--- | :--- |
| `blockwise` (default) | `recognition-blockwise/` | [Stern et al. 2018](https://arxiv.org/abs/1811.03115) blockwise parallel decoding: proposes several tokens per step (2.3 on average) and verifies them against the same decoder, so the output equals `ar`. A batch of lines is decoded together. On a CUDA GPU the decoder is 1.58× faster than `ar` (pages 0.588 → 0.512 s); on a CPU it is about 2% slower per page. |
| `ar` | `recognition/` | Greedy autoregressive decoding, one token per step, with a key/value cache so each step only runs the new token. |

### Models and devices

Every model runs on [ONNX Runtime](https://onnxruntime.ai), through Netra OCR's own `netra_ocr/inference/`; PyTorch isn't needed. The models are ONNX model folders in the Hugging Face repo [Netra-Lab/Netra-OCR](https://huggingface.co/Netra-Lab/Netra-OCR), one folder each (`lines/`, `layout/`, `recognition/`, `recognition-blockwise/`). Each one downloads the first time it's used, only the files the device needs, into the Hugging Face cache (`HF_HOME`, default `~/.cache/huggingface`); after that, `HF_HUB_OFFLINE=1` runs without a network.

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `NETRA_DEVICE` | `auto` | `auto` uses an NVIDIA GPU when the `gpu` extra is installed and one is present, else the CPU. Or `cpu`, `cuda`, `cuda:1`, `tensorrt`, `openvino`. |
| `NETRA_BUNDLES` | *(unset)* | A local folder with the same subfolders, used instead of Hugging Face (the Docker image does this). A model whose subfolder is missing still comes from Hugging Face, so a folder holding only a fine-tuned `recognition/` ([training/README.md](../training/README.md)) works. |

Install exactly one ONNX Runtime build: `pip install "netra-ocr[cpu]"` or `pip install "netra-ocr[gpu]"`. Their packages conflict, so don't install both.

### Post-processing

Raw decoder output is cleaned of common gibberish: control and replacement characters, and runaway repeats of characters, clusters or tokens from decoder loops. Machine-readable zone (MRZ) lines on passports and ID cards are detected and left alone, so legitimate `<` filler such as `IDKHM1011052875<<<<<<<<` survives.

### Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `image_path` | `str` | required | The input image. |
| `detector` | `str` | `yolo` | `yolo`, `tesseract` or `legacy`. |
| `conf` | `float` | `0.25` | YOLO confidence threshold. Only for `detector="yolo"`. |
| `pad` | `int` | `None` (auto) | Pixels added around each box. For `yolo` and `legacy`. |
| `output_path` | `str` | `None` | Destination file; the extension picks `.txt`, `.md`, `.json` or `.docx`. |
| `decoder` | `str` | `blockwise` | `blockwise` or `ar` (same text). |
| `batch_size` | `int` | `4` | Text lines decoded together. Larger batches wait for their longest line. |
| `save_debug` | `bool` | `False` | Write per-segment `.txt` and logo `.png` files to `debug_<name>/`. |

## 3. Web app and REST API

With Docker, see the README's Quick start. Without Docker:

```bash
pip install "netra-ocr[server,cpu]"     # or [server,gpu]
netra_ocr serve            # http://localhost:8000; add --host 0.0.0.0 to allow other machines
```

What it does:
- **Input:** a scan, a phone photo or a multi-page PDF (JPG, PNG, TIFF, BMP, WebP, PDF; up to 50 MB and 100 pages by default).
- **Layout analysis:** [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO) finds headings, paragraphs, tables, figures, captions, page headers and footers, and the reading order. Netra's line detector and recognizer then read the Khmer and English text.
- **Editable result:** a structured document, not a text dump. Fix misreads in the browser, with each block linked to its region on the page. Change a block's type, alignment and order, split or merge blocks, and edit table cells. Edits autosave, with undo.
- **What you edit is what you download:** each page is drawn from the same layout the original-layout Word export follows (`GET /v1/jobs/{id}/layout`): the measured fonts and sizes, the scan's line breaks, tables with their column widths and row heights, and logos and seals in place. Every page sits beside its scan at the same scale, so one scroll moves both. Pages are measured while they are read; documents read by an older version are measured the first time they are opened.
- **Export:** a Word document that rebuilds the original page (fonts, sizes, colours, placement, seals and signatures; see "Rebuilding the original page"), or a clean re-flowed one (real heading styles, native tables, per-page headers and footers), plus HTML, Markdown, JSON (blocks and bounding boxes) and plain text.

REST API, with interactive docs at `http://localhost:8000/docs`:

```bash
curl -F file=@scan.jpg http://localhost:8000/v1/ocr                 # image: returns the finished document
curl -F file=@letter.pdf http://localhost:8000/v1/ocr               # PDF: returns a job to poll
curl http://localhost:8000/v1/jobs/<id>                             # status and page progress
curl -OJ "http://localhost:8000/v1/jobs/<id>/export?format=docx"    # docx | html | md | json | txt
curl -OJ "http://localhost:8000/v1/jobs/<id>/export?format=docx&layout=reflow"   # clean, re-flowed Word
```

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `NETRA_API_KEY` | *(unset)* | Require `X-API-Key` / `Authorization: Bearer` on `/v1/*`. Set it before exposing the port beyond your machine. |
| `NETRA_MAX_UPLOAD_MB` / `NETRA_MAX_PDF_PAGES` | `50` / `100` | Upload limits. |
| `NETRA_JOB_TTL_HOURS` | `24` | Documents and their edits are deleted this long after the last change. |
| `NETRA_DETECTOR` / `NETRA_DECODER` | `yolo` / `blockwise` | Defaults for new uploads. |
| `NETRA_DEVICE` / `NETRA_BUNDLES` | `auto` / *(unset)* | See [Models and devices](#models-and-devices). |

**Building the image yourself.** Run `docker compose up --build`. The build ends with a smoke test that runs the line detector with and without layout analysis, both decoders, PDF input and every export format, so a broken image fails to build instead of failing on your first upload. The image has only the default `yolo` detector; the web app offers whichever detectors are installed (`/v1/info` lists them), so to add `legacy` or `tesseract`, install their extras (and the Tesseract binary) in your own image.

## 4. Without the package: the Hugging Face script

The original PyTorch checkpoints, with a standalone script (these need PyTorch and support beam search):

```bash
pip install torch torchvision transformers pillow huggingface_hub
wget https://huggingface.co/Darayut/khmer-text-recognition/resolve/main/configuration_khmerocr.py
wget https://huggingface.co/Darayut/khmer-text-recognition/resolve/main/inference.py
python inference.py --image "path/to/image.png" --method beam --beam_width 3
```

```python
from inference import KhmerOCR

ocr = KhmerOCR()                                             # downloads the weights
print(ocr.predict("test_image.jpg", method="beam", beam_width=3))
```
