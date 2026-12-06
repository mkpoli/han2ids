import * as ort from './ort/ort.wasm.min.mjs';
import { operatorArity, unify } from './ids.js';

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

function advance(stack, char) {
  while (stack.length && stack[stack.length - 1] === 0) stack.pop();
  if (!stack.length) return;
  stack[stack.length - 1] -= 1;
  const arity = operatorArity(char);
  if (arity) stack.push(arity);
  while (stack.length && stack[stack.length - 1] === 0) stack.pop();
}

function decode(model, memory, logits, posIndex, step) {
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

  let best = -Infinity;
  let choice = -1;
  if (!model.stack.length) {
    choice = EOS;
    best = logits[offset + EOS] - logsum;
  } else {
    for (let index = 4; index < width; index += 1) {
      if (controlIds.has(index)) continue;
      if (step === 0 && !opIds.has(index)) continue;
      const value = logits[offset + index] - logsum;
      if (value > best) {
        best = value;
        choice = index;
      }
    }
  }
  if (choice < 0) throw new InferenceError('The decoder produced no allowed token.');
  return { choice, logprob: best };
}

function prefixFor(model, dialect) {
  if (dialect === 'zitools' && model.prefixTokens['<zitools>'] != null) {
    return model.prefixTokens['<zitools>'];
  }
  return model.prefixTokens['<babel>'] ?? null;
}

async function run(model, input, { dialect = 'zitools' } = {}) {
  const images = new ort.Tensor('float32', input, [1, 3, 224, 224]);
  const encoded = await model.encoder.run({ images });
  const tokens = new BigInt64Array(MAX_LEN);
  tokens[0] = BigInt(BOS);
  const prefixId = prefixFor(model, dialect);
  let startCol = 1;
  if (prefixId != null) {
    tokens[1] = BigInt(prefixId);
    startCol = 2;
  }
  model.stack = [1];
  let score = 0;
  let steps = 0;
  let text = '';

  const maxSteps = MAX_LEN - startCol;
  for (let step = 0; step < maxSteps; step += 1) {
    const output = await model.decoder.run({
      memory: encoded.memory,
      tokens: new ort.Tensor('int64', tokens, [1, MAX_LEN]),
    });
    const { choice, logprob } = decode(model, encoded.memory, output.logits.data, startCol - 1 + step, step);
    score += logprob;
    steps += 1;
    if (choice === EOS) break;
    tokens[startCol + step] = BigInt(choice);
    text += model.itos[choice];
    advance(model.stack, model.itos[choice]);
  }

  const readingScore = Math.exp(score / Math.max(1, steps));
  const valid = Boolean(text) && model.stack.length === 0;
  return [{ ids: text, unified: unify(text, model.forms), score: readingScore, variant: 'em', valid }];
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
