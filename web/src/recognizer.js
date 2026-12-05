// Text-line recognizer in the browser: the same model files and the same
// arithmetic as netra_ocr/inference/recognizer.py, so both give the same text.

import { resizeGrayPIL, toGray, toPixels } from "./image.js";
import { openModel } from "./model.js";
import { release, resolveDevice } from "./session.js";

const f32 = Math.fround;

// ── pre-processing ───────────────────────────────────────────────────────────

/** Line image -> chunks [N, 1, height, chunk_width], rounded to float32 after
 *  every operation like the Python side's numpy float32 math. */
export function chunkLine(pixels, { height, chunk_width, chunk_overlap, min_width,
                                    pad_value = 1.0, mean = 0.5, std = 0.5 }) {
  const width = Math.max(min_width, Math.trunc((height * pixels.width) / pixels.height));
  const gray = resizeGrayPIL(toGray(pixels), pixels.width, pixels.height, width, height);
  const stride = chunk_width - chunk_overlap;
  const count = Math.ceil(width / stride);
  const data = new Float32Array(count * height * chunk_width);
  const padded = f32(f32(f32(pad_value) - f32(mean)) / f32(std));
  for (let c = 0; c < count; c++) {
    const start = c * stride;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < chunk_width; x++) {
        const sx = start + x;
        data[(c * height + y) * chunk_width + x] = sx < width
          ? f32(f32(f32(gray[y * width + sx] / 255) - f32(mean)) / f32(std))
          : padded;
      }
    }
  }
  return { data, dims: [count, 1, height, chunk_width] };
}

// ── tokens -> text ───────────────────────────────────────────────────────────

export function makeVocab(tokenToId, { sos = "<sos>", eos = "<eos>", pad = "<pad>", unk = "<unk>" } = {}) {
  const idToToken = new Map(Object.entries(tokenToId).map(([token, id]) => [id, token]));
  const ids = { sos: tokenToId[sos], eos: tokenToId[eos], pad: tokenToId[pad], unk: tokenToId[unk] };
  return {
    sosId: ids.sos,
    eosId: ids.eos,
    decode(tokens) {
      let text = "";
      for (const id of tokens) {
        if (id === ids.sos || id === ids.pad) continue;
        if (id === ids.eos) break;
        const token = idToToken.get(id) ?? "";
        const special = [...token].length > 1 && token.startsWith("<") && token.endsWith(">");
        text += id === ids.unk || special ? " " : token;
      }
      return text;
    },
  };
}

const NOISE = /[�\x00-\x08\x0b\x0c\x0e-\x1f]/gu;
const REPEAT_CLUSTER = /(\S{2,20}?)\1{1,}/gu;
const REPEAT_TOKEN = /(\S+)(?:\s+\1)+/gu;
const SPACES = /\s{2,}/gu;

function isMrzLine(text) {
  const stripped = [...text.replaceAll(" ", "")];
  if (stripped.length < 10 || !stripped.join("").includes("<<")) return false;
  return stripped.filter((c) => /[A-Z0-9<]/.test(c)).length / stripped.length >= 0.85;
}

/** Remove decoder artifacts (see clean_text in recognizer.py). */
export function cleanText(input, maxRepeat = 3) {
  let text = input.replace(NOISE, "");
  if (isMrzLine(text)) return text.replace(SPACES, " ").trim();
  text = text.replace(new RegExp(`(.)\\1{${maxRepeat},}`, "gu"), "$1");
  for (let i = 0; i < 3; i++) {
    const collapsed = text.replace(REPEAT_CLUSTER, "$1");
    if (collapsed === text) break;
    text = collapsed;
  }
  return text.replace(REPEAT_TOKEN, "$1").replace(SPACES, " ").trim();
}

// ── decoding ─────────────────────────────────────────────────────────────────
// Both decoders take a batch: cross_k/cross_v [layers, B, heads, S, head_dim]
// with a cross_mask [B, S] (0 for real encoder positions, -Infinity for
// padding), and return one {ids, probs} per line, like recognizer.py.

function argmaxRow(data, offset, size) {
  let best = 0;
  for (let i = 1; i < size; i++) if (data[offset + i] > data[offset + best]) best = i;
  return best;
}

function probability(data, offset, size, token) {
  let total = 0;
  const top = data[offset + token];
  for (let i = 0; i < size; i++) total += Math.exp(data[offset + i] - top);
  return 1 / total;
}

function int64Rows(session, rows) {
  const width = rows[0].length;
  return session.tensor("int64", BigInt64Array.from(rows.flat(), BigInt), [rows.length, width]);
}

/** Greedy decoding with a KV cache: each step feeds only the newest token. A
 *  batch runs in lockstep; finished lines are fed (and ignored) until all end. */
export function greedyDecoder({ layers, heads, head_dim, max_len }) {
  return {
    async decode(step, crossK, crossV, crossMask, sosId, eosId) {
      const batch = crossMask.dims[0];
      let pastK = step.tensor("float32", new Float32Array(0), [layers, batch, heads, 0, head_dim]);
      let pastV = pastK;
      const ids = Array.from({ length: batch }, () => [sosId]);
      const probs = Array.from({ length: batch }, () => []);
      const running = new Array(batch).fill(true);
      let last = new Array(batch).fill(sosId);
      for (let i = 0; i < max_len; i++) {
        const out = await step.run({ tokens: int64Rows(step, last.map((t) => [t])), past_k: pastK, past_v: pastV,
                                     cross_k: crossK, cross_v: crossV, cross_mask: crossMask });
        const vocab = out.logits.dims[2];
        const logits = out.logits.data;
        last = last.map((_, b) => argmaxRow(logits, b * vocab, vocab));
        for (let b = 0; b < batch; b++) {
          if (!running[b]) continue;
          probs[b].push(probability(logits, b * vocab, vocab, last[b]));
          if (last[b] === eosId) running[b] = false;
          else ids[b].push(last[b]);
        }
        release(pastK); release(pastV);
        pastK = out.present_k; pastV = out.present_v;
        if (!running.some(Boolean)) break;
      }
      release(pastK); release(pastV);
      return ids.map((line, b) => ({ ids: line, probs: probs[b] }));
    },
  };
}

// Keep the first `length` positions (axis 3) of a [layers, B, heads, P, head_dim] cache.
function trimCache(session, tensor, length) {
  const [L, B, H, P, D] = tensor.dims;
  const out = new Float32Array(L * B * H * length * D);
  for (let block = 0; block < L * B * H; block++) {
    out.set(tensor.data.subarray(block * P * D, block * P * D + length * D), block * length * D);
  }
  return session.tensor("float32", out, [L, B, H, length, D]);
}

/** Blockwise parallel decoding (see BlockwiseDecoder in recognizer.py): same
 *  text as greedy, several tokens per forward pass. A batch is decoded
 *  together: each round every unfinished line commits the fewest tokens any
 *  of them verified (the cache length is shared), and a line that verified
 *  more feeds the rest again next round as known tokens. */
export function blockwiseDecoder({ layers, heads, head_dim, max_len, block_size }) {
  const stats = { rounds: 0, tokens: 0 };
  return {
    stats,
    async decode(step, crossK, crossV, crossMask, sosId, eosId) {
      const batch = crossMask.dims[0];
      let pastK = step.tensor("float32", new Float32Array(0), [layers, batch, heads, 0, head_dim]);
      let pastV = pastK;
      const ids = Array.from({ length: batch }, () => [sosId]);
      const probs = Array.from({ length: batch }, () => []);
      const known = Array.from({ length: batch }, () => []);      // verified, not committed: [token, prob]
      const proposals = Array.from({ length: batch }, () => []);
      const finished = new Array(batch).fill(null);

      const finish = (b) => {
        for (const [token, prob] of known[b]) {
          if (ids[b].length - 1 >= max_len) break;
          probs[b].push(prob);
          if (token === eosId) break;
          ids[b].push(token);
        }
        finished[b] = { ids: ids[b], probs: probs[b] };
      };

      while (finished.some((f) => f === null)) {
        const cache = pastK.dims[3];
        const room = max_len - cache;                 // never feed a position past max_len - 1
        const rows = [];
        for (let b = 0; b < batch; b++) {
          if (finished[b]) { rows.push([eosId]); continue; }
          proposals[b] = proposals[b].slice(0, Math.max(0, room - 1 - known[b].length));
          rows.push([ids[b].at(-1), ...known[b].map(([t]) => t), ...proposals[b]]);
        }
        const width = Math.max(...rows.map((r) => r.length));
        const padded = rows.map((r) => [...r, ...new Array(width - r.length).fill(eosId)]);
        const out = await step.run({ tokens: int64Rows(step, padded), past_k: pastK, past_v: pastV,
                                     cross_k: crossK, cross_v: crossV, cross_mask: crossMask });
        const vocab = out.logits.dims[2];
        const logits = out.logits.data;
        const n = block_size - 1;
        const at = (b, i) => (b * width + i) * vocab;

        let commit = null;
        for (let b = 0; b < batch; b++) {
          if (finished[b]) continue;
          const start = known[b].length;
          let accepted = 0;
          while (accepted < proposals[b].length && argmaxRow(logits, at(b, start + accepted), vocab) === proposals[b][accepted]) {
            accepted++;
          }
          let fresh = [...proposals[b].slice(0, accepted), argmaxRow(logits, at(b, start + accepted), vocab)];
          if (fresh.includes(eosId)) fresh = fresh.slice(0, fresh.indexOf(eosId) + 1);
          fresh.forEach((t, i) => known[b].push([t, probability(logits, at(b, start + i), vocab, t)]));
          stats.rounds++;
          stats.tokens += fresh.length;
          const offset = (b * width + start + accepted) * n;
          proposals[b] = Array.from(out.proposal_ids.data.subarray(offset, offset + n), Number);
          if (known[b].some(([t]) => t === eosId) || ids[b].length - 1 + known[b].length >= max_len) {
            finish(b);
            continue;
          }
          commit = commit === null ? known[b].length : Math.min(commit, known[b].length);
        }
        if (commit === null) break;

        for (let b = 0; b < batch; b++) {
          if (finished[b]) continue;
          for (const [token, prob] of known[b].slice(0, commit)) { ids[b].push(token); probs[b].push(prob); }
          known[b] = known[b].slice(commit);
        }
        pastK = trimCache(step, out.present_k, cache + commit);
        pastV = trimCache(step, out.present_v, cache + commit);
      }
      return finished;
    },
  };
}

// ── the recognizer ───────────────────────────────────────────────────────────

/**
 * Load a recognizer: image of one line -> {text, confidence}.
 * @param source  model folder URL or "hf://Netra-Lab/Netra-OCR/recognition"
 * @param options.ort      the onnxruntime-web module
 * @param options.device   "auto" (WebGPU if available, else WebAssembly), "webgpu" or "wasm"
 * @param options.variant  force a precision variant; default: the config's preference for the device
 * @param options.readFile (name) => ArrayBuffer, to read files from somewhere other than a URL
 */
export async function loadRecognizer(source, { ort, device = "auto", variant, readFile } = {}) {
  const model = await openModel(source, { readFile });
  device = resolveDevice(device);
  variant = variant !== undefined ? variant : model.pickVariant(device);
  const { preprocess, decoder: decoderSettings, tokenizer, postprocess = [] } = model.settings;
  const { type, ...shape } = decoderSettings;
  const decoder = type === "blockwise-kv" ? blockwiseDecoder(shape) : greedyDecoder(shape);
  const { vocab: vocabFile, type: _, ...specials } = tokenizer;
  const vocab = makeVocab(await model.json(vocabFile), specials);
  const cleanup = postprocess.find((p) => p.type === "ocr-text-cleanup");
  // Plain greedy keeps the KV cache in GPU memory between steps; blockwise
  // trims the cache on the CPU every round, so it reads it back anyway.
  const { encoder, decoder_step: step } = await model.sessions(ort, device, variant, {
    encoder: ["cross_k", "cross_v"],
    decoder_step: type === "kv-cache" ? ["present_k", "present_v"] : [],
  });

  const finish = ({ ids, probs }) => {
    let text = vocab.decode(ids);
    if (cleanup) text = cleanText(text, cleanup.max_repeat ?? 3);
    return { text, confidence: probs.length ? probs.reduce((a, b) => a + b, 0) / probs.length : 0 };
  };

  async function recognize(image) {
    const { data, dims } = chunkLine(await toPixels(image), preprocess);
    const cross = await encoder.run({ chunks: encoder.tensor("float32", data, dims) });
    const S = cross.cross_k.dims[3];
    const mask = step.tensor("float32", new Float32Array(S), [1, S]);
    const [result] = await decoder.decode(step, cross.cross_k, cross.cross_v, mask, vocab.sosId, vocab.eosId);
    release(cross.cross_k);
    release(cross.cross_v);
    return finish(result);
  }

  // Many lines, decoded batchSize at a time (see Recognizer.batch in
  // recognizer.py): encoded one by one in order of width, then each group's
  // encoder outputs zero-padded to its longest line and masked.
  async function batch(images, batchSize = 4) {
    const chunks = [];
    for (const image of images) chunks.push(chunkLine(await toPixels(image), preprocess));
    const order = [...chunks.keys()].sort((a, b) => chunks[a].dims[0] - chunks[b].dims[0]);
    const encoded = new Map();
    for (const i of order) {
      const out = await encoder.run({ chunks: encoder.tensor("float32", chunks[i].data, chunks[i].dims) });
      const read = async (t) => {
        const values = t.location === "gpu-buffer" ? await t.getData(true) : t.data;
        return { data: values, dims: t.dims };
      };
      encoded.set(i, { k: await read(out.cross_k), v: await read(out.cross_v) });
    }
    const results = new Array(images.length);
    for (let start = 0; start < order.length; start += batchSize) {
      const group = order.slice(start, start + batchSize);
      const [L, , H, , D] = encoded.get(group[0]).k.dims;
      const longest = Math.max(...group.map((i) => encoded.get(i).k.dims[3]));
      const B = group.length;
      const k = new Float32Array(L * B * H * longest * D), v = new Float32Array(k.length);
      const mask = new Float32Array(B * longest);
      group.forEach((i, row) => {
        const { k: ki, v: vi } = encoded.get(i);
        const S = ki.dims[3];
        for (let l = 0; l < L; l++) {
          for (let h = 0; h < H; h++) {
            const src = (l * H + h) * S * D, dst = ((l * B + row) * H + h) * longest * D;
            k.set(ki.data.subarray(src, src + S * D), dst);
            v.set(vi.data.subarray(src, src + S * D), dst);
          }
        }
        mask.fill(-Infinity, row * longest + S, (row + 1) * longest);
      });
      const dims = [L, B, H, longest, D];
      const decoded = await decoder.decode(step, step.tensor("float32", k, dims), step.tensor("float32", v, dims),
                                           step.tensor("float32", mask, [B, longest]), vocab.sosId, vocab.eosId);
      group.forEach((i, row) => { results[i] = finish(decoded[row]); });
    }
    return results;
  }

  return { name: model.name, device, variant, decoder, recognize, batch };
}
