// Best-effort handwriting event outbox for /ocr/ Draw mode.
// Mirrors tangut-input's resilient pattern: queues in localStorage, batches up to 20 events / 48 KB,
// never throws or blocks the UI, and stops retrying on 501/503 until reload.

const ENDPOINT = './api/record';
const SESSION_KEY = 'han2ids:session';
const OUTBOX_KEY = 'han2ids:outbox';
const KEEP = 200;
const EVENTS = 20;
const BYTES = 48_000;

let refused = false;
let sending = false;

function sessionId() {
  try {
    let id = localStorage.getItem(SESSION_KEY);
    if (!id) {
      id = crypto.randomUUID();
      localStorage.setItem(SESSION_KEY, id);
    }
    return id;
  } catch {
    return null;
  }
}

function readOutbox() {
  try {
    const parsed = JSON.parse(localStorage.getItem(OUTBOX_KEY) ?? '[]');
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeOutbox(events) {
  try {
    if (events.length) localStorage.setItem(OUTBOX_KEY, JSON.stringify(events.slice(-KEEP)));
    else localStorage.removeItem(OUTBOX_KEY);
  } catch {
    // Ignore quota or storage errors; recording must never affect the page.
  }
}

function batchOf(events) {
  const batch = [];
  let bytes = 2;
  for (const event of events) {
    if (batch.length >= EVENTS) break;
    const size = JSON.stringify(event).length + 1;
    if (bytes + size > BYTES) break;
    batch.push(event);
    bytes += size;
  }
  return batch;
}

async function send() {
  if (sending || refused) return;
  sending = true;
  try {
    while (!refused) {
      const queued = readOutbox();
      const batch = batchOf(queued);
      if (!batch.length) break;
      const response = await fetch(ENDPOINT, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(batch),
        keepalive: true,
      });
      if (response.ok) {
        writeOutbox(readOutbox().slice(batch.length));
        continue;
      }
      if (response.status === 429) break;
      if (response.status >= 400 && response.status < 500) {
        writeOutbox(readOutbox().slice(batch.length));
        continue;
      }
      if (response.status === 501 || response.status === 503) refused = true;
      break;
    }
  } catch {
    // Offline or static-only server; keep queued for next event.
  } finally {
    sending = false;
  }
}

/**
 * Queue a handwriting drawing event for best-effort delivery.
 * @param {Record<string, any>} event
 */
export function recordDrawing(event) {
  if (!event || !Array.isArray(event.strokes) || !event.strokes.length) return;
  const events = readOutbox();
  events.push({ ...event, type: 'drawing', session: sessionId(), at: new Date().toISOString() });
  writeOutbox(events);
  void send();
}

export function flushRecords() {
  void send();
}

if (typeof addEventListener === 'function') {
  addEventListener('online', flushRecords);
  if (typeof requestIdleCallback === 'function') requestIdleCallback(flushRecords);
  else setTimeout(flushRecords, 2000);
}
