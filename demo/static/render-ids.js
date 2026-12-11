import { operatorArity, split } from './ids.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const CUSTOM_TOKEN = /^(?:\{\d+\}|&[A-Za-z0-9+_-]+;|#\([^()]+\))$/;
const SCOPE_GAP = 5;
const cleanups = new WeakMap();

export function isCustomToken(token) {
  return CUSTOM_TOKEN.test(token);
}

/** Assign preorder tree paths to each token in an IDS string. */
export function tokenizeWithPaths(text) {
  const rawTokens = split(text);
  const result = [];
  const stack = [];
  let rootSeen = false;

  for (const token of rawTokens) {
    while (stack.length && stack[stack.length - 1].remaining === 0) stack.pop();
    let path;
    if (stack.length) {
      const top = stack[stack.length - 1];
      path = [...top.path, top.nextChild];
      top.nextChild += 1;
      top.remaining -= 1;
    } else if (!rootSeen) {
      path = [];
      rootSeen = true;
    } else {
      path = [];
    }
    const arity = operatorArity(token);
    result.push({
      text: token,
      path,
      operator: Boolean(arity),
      custom: isCustomToken(token),
    });
    if (arity) stack.push({ path, remaining: arity, nextChild: 0 });
  }
  return result;
}

/** Compute scope bracket lead curves and operand segments matching ids-input's sequenceScopes. */
export function computeScopes(tokens, bounds) {
  const nodes = [];
  const paths = new Map();
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i];
    const box = bounds[i];
    if (!box || box.right <= box.left) continue;
    const key = token.path.join('.');
    if (paths.has(key)) continue;
    const node = { token, box, children: [], operator: token.operator, height: 0, right: box.right };
    paths.set(key, node);
    nodes.push(node);
    if (token.path.length) paths.get(token.path.slice(0, -1).join('.'))?.children.push(node);
  }

  for (let i = nodes.length - 1; i >= 0; i--) {
    const node = nodes[i];
    let childHeight = 0;
    for (const child of node.children) {
      childHeight = Math.max(childHeight, child.height);
      node.right = Math.max(node.right, child.right);
    }
    node.height = node.operator ? childHeight + 1 : 0;
  }

  const inset = SCOPE_GAP / 2;
  return nodes
    .filter(node => node.operator && node.children.length > 0)
    .map(({ token, box, children, height }) => {
      const lane = height - 1;
      const y = 4 + lane * 6;
      const segments = children.map(child => {
        const left = child.box.left + inset;
        const right = Math.max(left, child.right - inset);
        return { path: child.token.path, d: `M ${left} ${y} H ${right}` };
      });
      const start = box.left + (box.inkLeft ?? 0) + 1;
      const end = children[0] ? children[0].box.left + inset - SCOPE_GAP : box.right;
      return {
        path: token.path,
        lane,
        lead: `M ${start} 0 C ${start} ${y}, ${end - 4} ${y}, ${end} ${y}`,
        segments,
      };
    });
}

function svgEl(tag, attrs) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}

function isDescendantOrSame(pathKey, targetKey) {
  if (targetKey === null) return false;
  if (targetKey === '') return true;
  return pathKey === targetKey || pathKey.startsWith(`${targetKey}.`);
}

function createTokenSpan(token) {
  const span = document.createElement('span');
  span.className = 'ids-token';
  if (token.operator) span.classList.add('idc');
  if (token.custom) span.classList.add('ids-custom');
  span.dataset.character = token.text;
  span.dataset.path = token.path.join('.');
  span.textContent = token.text;
  return span;
}

export function renderIds(element, text, { scopes = false } = {}) {
  const prevCleanup = cleanups.get(element);
  if (prevCleanup) {
    prevCleanup();
    cleanups.delete(element);
  }

  if (!text) {
    element.replaceChildren();
    return;
  }

  const tokens = tokenizeWithPaths(text);
  if (!scopes) {
    const fragment = document.createDocumentFragment();
    for (const token of tokens) fragment.append(createTokenSpan(token));
    element.replaceChildren(fragment);
    return;
  }

  const run = document.createElement('div');
  run.className = 'sequence-run';
  const spans = tokens.map(token => {
    const span = createTokenSpan(token);
    run.append(span);
    return span;
  });

  const svg = svgEl('svg', { class: 'sequence-scopes', width: '100%', height: '0', 'aria-hidden': 'true' });
  run.append(svg);
  element.replaceChildren(run);

  let hoveredKey = null;
  const applyHover = () => {
    for (const span of spans) {
      span.classList.toggle('hovered', isDescendantOrSame(span.dataset.path ?? '', hoveredKey));
    }
    for (const path of svg.querySelectorAll('path[data-path]')) {
      const key = path.getAttribute('data-path') ?? '';
      path.classList.toggle('scope-hovered', isDescendantOrSame(key, hoveredKey));
    }
  };

  const onPointerMove = event => {
    const target = event.target instanceof Element ? event.target.closest('span.ids-token') : null;
    const nextKey = target ? (target.dataset.path ?? '') : null;
    if (nextKey === hoveredKey) return;
    hoveredKey = nextKey;
    applyHover();
  };
  const onPointerLeave = () => {
    if (hoveredKey === null) return;
    hoveredKey = null;
    applyHover();
  };
  run.addEventListener('pointermove', onPointerMove);
  run.addEventListener('pointerleave', onPointerLeave);

  let frame = 0;
  let alive = true;
  const measure = () => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      if (!alive || !run.isConnected) return;
      const origin = run.getBoundingClientRect().left;
      const style = getComputedStyle(run);
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      if (ctx) ctx.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;

      const bounds = spans.map((span, i) => {
        const box = span.getBoundingClientRect();
        const ch = [...tokens[i].text][0] ?? '';
        const metrics = ctx && tokens[i].operator ? ctx.measureText(ch) : null;
        const inkLeft = metrics && Number.isFinite(metrics.actualBoundingBoxLeft)
          ? Math.max(0, -metrics.actualBoundingBoxLeft)
          : 0;
        return { left: box.left - origin, right: box.right - origin, inkLeft };
      });

      const scopeList = computeScopes(tokens, bounds);
      const maxLane = scopeList.reduce((max, s) => Math.max(max, s.lane), -1);
      const scopeHeight = maxLane >= 0 ? (maxLane + 1) * 6 + 6 : 0;
      svg.setAttribute('height', String(scopeHeight));
      run.style.setProperty('--scope-height', `${scopeHeight}px`);

      const frag = document.createDocumentFragment();
      for (const scope of scopeList) {
        const group = svgEl('g', { 'data-path': scope.path.join('.') });
        group.append(svgEl('path', {
          class: 'scope-lead',
          'data-path': scope.path.join('.'),
          d: scope.lead,
        }));
        for (const seg of scope.segments) {
          group.append(svgEl('path', {
            class: 'scope-segment',
            'data-path': seg.path.join('.'),
            d: seg.d,
          }));
        }
        frag.append(group);
      }
      svg.replaceChildren(frag);
      applyHover();
    });
  };

  const ro = new ResizeObserver(measure);
  ro.observe(run);
  const onFontsDone = () => measure();
  document.fonts?.addEventListener('loadingdone', onFontsDone);
  document.fonts?.ready.then(() => { if (alive) measure(); });
  measure();

  cleanups.set(element, () => {
    alive = false;
    cancelAnimationFrame(frame);
    ro.disconnect();
    document.fonts?.removeEventListener('loadingdone', onFontsDone);
    run.removeEventListener('pointermove', onPointerMove);
    run.removeEventListener('pointerleave', onPointerLeave);
  });
}
