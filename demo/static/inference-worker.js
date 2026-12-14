import * as ort from './ort/ort.wasm.min.mjs';
import { normalizeDialect, operatorArity, unify } from './ids.js';

const MAX_LEN = 48;
const BOS = 1;
const EOS = 2;

function isControlToken(token) {
  return Boolean(token) && token.length > 2 && token[0] === '<' && token[token.length - 1] === '>';
}

class ModelLoadError extends Error {
  constructor(message, options) {
    super(message, options);
    this.name = 'ModelLoadError';
  }
}

class InferenceError extends Error {
  constructor(message, options) {
    super(message, options);
    this.name = 'InferenceError';
  }
}

let ready = null;

function url(path) {
  return new URL(path, import.meta.url);
}

async function fetchProgress(target, report, signal) {
  const response = await fetch(target, { signal });
  if (!response.ok) throw new ModelLoadError(`HTTP ${response.status}`);
  const length = Number(response.headers.get('content-length'));
  const encoding = response.headers.get('content-encoding');
  // Fetch exposes decoded bytes, while Content-Length can describe encoded bytes.
  let total = (!encoding || encoding.toLowerCase() === 'identity') && Number.isSafeInteger(length) && length > 0 ? length : null;
  let loaded = 0;
  report({ loaded, total, done: false });
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    report({ loaded: bytes.length, total: bytes.length, done: true });
    return bytes;
  }
  const reader = response.body.getReader();
  const chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    if (total !== null && loaded > total) total = null;
    report({ loaded, total, done: false });
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  report({ loaded, total: loaded, done: true });
  return bytes;
}

async function initialize(onProgress) {
  ort.env.wasm.wasmPaths = url('./ort/').href;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  let itos;
  let forms;
  try {
    const responses = await Promise.all([fetch(url('./models/itos.json')), fetch(url('./models/forms.json'))]);
    for (const response of responses) if (!response.ok) throw new Error(`HTTP ${response.status}`);
    [itos, forms] = await Promise.all(responses.map(response => response.json()));
  } catch (error) {
    throw new ModelLoadError('The vocabulary could not be loaded.', { cause: error });
  }

  const downloads = [null, null];
  const controller = new AbortController();
  let active = true;
  const reportDownload = index => download => {
    if (!active) return;
    downloads[index] = download;
    if (downloads.every(item => item?.done)) {
      onProgress?.(0.95);
    } else if (downloads.some(item => item?.total == null)) {
      onProgress?.(null);
    } else {
      const loaded = downloads.reduce((sum, item) => sum + item.loaded, 0);
      const total = downloads.reduce((sum, item) => sum + item.total, 0);
      // Leave the last 5% for session creation, even if a server reports an inaccurate length.
      onProgress?.(Math.min(0.949999, 0.95 * loaded / total));
    }
  };
  onProgress?.(null);
  let encoderBytes, decoderBytes;
  try {
    [encoderBytes, decoderBytes] = await Promise.all([
      fetchProgress(url('./models/encoder-int8.onnx'), reportDownload(0), controller.signal).catch(error => {
        throw error instanceof ModelLoadError ? error : new ModelLoadError('The encoder could not be loaded.', { cause: error });
      }),
      fetchProgress(url('./models/decoder-int8.onnx'), reportDownload(1), controller.signal).catch(error => {
        throw error instanceof ModelLoadError ? error : new ModelLoadError('The decoder could not be loaded.', { cause: error });
      }),
    ]);
  } catch (error) {
    active = false;
    controller.abort();
    throw error;
  }

  try {
    const [encoder, decoder] = await Promise.all([
      ort.InferenceSession.create(encoderBytes, { executionProviders: ['wasm'] }),
      ort.InferenceSession.create(decoderBytes, { executionProviders: ['wasm'] }),
    ]);
    onProgress?.(1);
    const prefixTokens = {};
    for (const key of ['<babel>', '<zitools>']) {
      const idx = itos.indexOf(key);
      if (idx >= 0) prefixTokens[key] = idx;
    }
    return {
      encoder,
      decoder,
      itos,
      forms,
      prefixTokens,
      opIds: new Set(itos.map((char, index) => (operatorArity(char) ? index : -1)).filter(index => index >= 0)),
      controlIds: new Set(itos.map((char, index) => (isControlToken(char) ? index : -1)).filter(index => index >= 0)),
    };
  } catch (error) {
    throw new ModelLoadError('The model sessions could not be created.', { cause: error });
  }
}

export { initialize };

async function model(onProgress) {
  if (!ready) {
    const load = { listeners: new Set(), promise: null };
    load.promise = initialize(fraction => {
      for (const listener of load.listeners) listener(fraction);
    }).catch(error => {
      if (ready === load) ready = null;
      throw error;
    });
    ready = load;
  }
  const load = ready;
  if (onProgress) load.listeners.add(onProgress);
  try {
    return await load.promise;
  } finally {
    load.listeners.delete(onProgress);
  }
}

const BEAM_SIZE = 4;

function advance(stack, char) {
  const next = stack.slice();
  while (next.length && next[next.length - 1] === 0) next.pop();
  if (!next.length) return next;
  next[next.length - 1] -= 1;
  const arity = operatorArity(char);
  if (arity) next.push(arity);
  while (next.length && next[next.length - 1] === 0) next.pop();
  return next;
}

function topAllowed(model, stack, logits, posIndex, step, k) {
  const { itos, opIds, controlIds } = model;
  const width = itos.length;
  const offset = posIndex * width;
  let maximum = -Infinity;
  for (let index = 0; index < width; index += 1) {
    const value = logits[offset + index];
    if (value > maximum) maximum = value;
  }
  let sum = 0;
  for (let index = 0; index < width; index += 1) sum += Math.exp(logits[offset + index] - maximum);
  const logsum = maximum + Math.log(sum);

  if (!stack.length) {
    return [{ choice: EOS, logprob: logits[offset + EOS] - logsum }];
  }

  const best = [];
  for (let index = 4; index < width; index += 1) {
    if (controlIds.has(index)) continue;
    if (step === 0 && !opIds.has(index)) continue;
    const lp = logits[offset + index] - logsum;
    if (best.length < k || lp > best[best.length - 1].logprob) {
      let pos = best.length;
      while (pos > 0 && best[pos - 1].logprob < lp) pos -= 1;
      best.splice(pos, 0, { choice: index, logprob: lp });
      if (best.length > k) best.pop();
    }
  }
  if (!best.length) throw new InferenceError('The decoder produced no allowed token.');
  return best;
}

function prefixFor(model, dialect) {
  if (dialect === 'zitools' && model.prefixTokens['<zitools>'] != null) {
    return model.prefixTokens['<zitools>'];
  }
  return model.prefixTokens['<babel>'] ?? null;
}

async function run(model, input, { dialect = 'zitools', topK = BEAM_SIZE } = {}) {
  const beamSize = Math.max(1, Math.min(6, topK));
  const images = new ort.Tensor('float32', input, [1, 3, 224, 224]);
  const encoded = await model.encoder.run({ images });
  const initTokens = new BigInt64Array(MAX_LEN);
  initTokens[0] = BigInt(BOS);
  const prefixId = prefixFor(model, dialect);
  let startCol = 1;
  if (prefixId != null) {
    initTokens[1] = BigInt(prefixId);
    startCol = 2;
  }

  let beams = [{ tokens: initTokens, stack: [1], text: '', score: 0, steps: 0, done: false }];
  const maxSteps = MAX_LEN - startCol;

  for (let step = 0; step < maxSteps; step += 1) {
    if (beams.every(beam => beam.done)) break;
    const nextBeams = [];
    for (const beam of beams) {
      if (beam.done) {
        nextBeams.push(beam);
        continue;
      }
      const output = await model.decoder.run({
        memory: encoded.memory,
        tokens: new ort.Tensor('int64', beam.tokens, [1, MAX_LEN]),
      });
      const options = topAllowed(model, beam.stack, output.logits.data, startCol - 1 + step, step, beamSize);
      for (const { choice, logprob } of options) {
        if (choice === EOS) {
          nextBeams.push({
            tokens: beam.tokens,
            stack: beam.stack,
            text: beam.text,
            score: beam.score + logprob,
            steps: beam.steps + 1,
            done: true,
          });
        } else {
          const nextTokens = beam.tokens.slice();
          nextTokens[startCol + step] = BigInt(choice);
          const char = model.itos[choice];
          nextBeams.push({
            tokens: nextTokens,
            stack: advance(beam.stack, char),
            text: beam.text + char,
            score: beam.score + logprob,
            steps: beam.steps + 1,
            done: false,
          });
        }
      }
    }
    nextBeams.sort((a, b) => (b.score / Math.max(1, b.steps)) - (a.score / Math.max(1, a.steps)));
    beams = nextBeams.slice(0, beamSize);
  }

  const unique = new Map();
  for (const beam of beams) {
    if (!beam.text) continue;
    const normalized = normalizeDialect(beam.text, dialect, model.forms);
    const readingScore = Math.exp(beam.score / Math.max(1, beam.steps));
    const valid = beam.stack.length === 0;
    const existing = unique.get(normalized);
    if (!existing || readingScore > existing.score) {
      unique.set(normalized, {
        ids: normalized,
        unified: unify(normalized, model.forms),
        score: readingScore,
        variant: 'em',
        valid,
      });
    }
  }
  return [...unique.values()]
    .sort((a, b) => Number(b.valid) - Number(a.valid) || b.score - a.score)
    .slice(0, beamSize);
}

async function recognize(input, { onProgress, dialect = 'zitools' } = {}) {
  let loaded;
  try {
    loaded = await model(onProgress);
  } catch (error) {
    throw error instanceof ModelLoadError ? error : new ModelLoadError('The model could not be loaded.', { cause: error });
  }
  try {
    return await run(loaded, input, { dialect });
  } catch (error) {
    throw error instanceof InferenceError ? error : new InferenceError('The glyph could not be read.', { cause: error });
  }
}

self.onmessage = async event => {
  const { type, requestId, input, dialect } = event.data || {};
  if (type !== 'recognize') return;
  try {
    const readings = await recognize(new Float32Array(input), {
      dialect,
      onProgress: fraction => self.postMessage({ type: 'progress', requestId, fraction }),
    });
    self.postMessage({ type: 'result', requestId, readings });
  } catch (error) {
    self.postMessage({
      type: 'error',
      requestId,
      name: error?.name || 'InferenceError',
      message: error?.message || 'The glyph could not be read.',
    });
  }
};
