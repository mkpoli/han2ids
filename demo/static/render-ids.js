import { IDC } from './ids.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

// Geometric operator icons matching ids-input's OperatorIcon (24x24 viewBox).
const OPERATOR_ICONS = {
  '⿰': { part: [[3, 3, 10.75, 21], [13.25, 3, 21, 21]] },
  '⿱': { part: [[3, 3, 21, 10.75], [3, 13.25, 21, 21]] },
  '⿲': { part: [[2.5, 3, 8, 21], [9.25, 3, 14.75, 21], [16, 3, 21.5, 21]] },
  '⿳': { part: [[3, 2.5, 21, 8], [3, 9.25, 21, 14.75], [3, 16, 21, 21.5]] },
  '⿴': { wrap: 'M4 4H20V20H4Z', part: [[8, 8, 16, 16]] },
  '⿵': { wrap: 'M4 21V4H20V21', part: [[8, 8, 16, 21]] },
  '⿶': { wrap: 'M4 3V20H20V3', part: [[8, 3, 16, 16]] },
  '⿷': { wrap: 'M21 4H4V20H21', part: [[8, 8, 21, 16]] },
  '⿼': { wrap: 'M3 4H20V20H3', part: [[3, 8, 16, 16]] },
  '⿸': { wrap: 'M21 4H4V21', part: [[8, 8, 21, 21]] },
  '⿹': { wrap: 'M3 4H20V21', part: [[3, 8, 16, 21]] },
  '⿺': { wrap: 'M4 3V20H21', part: [[8, 3, 21, 16]] },
  '⿽': { wrap: 'M20 3V20H3', part: [[3, 3, 16, 16]] },
  '⿻': { part: [[3, 3, 15, 15], [9, 9, 21, 21]] },
  '⿾': { mark: ['M9.5 5H4V19M4 11.5H8.5'], accent: ['M14.5 5H20V19M20 11.5H15.5'], dashed: ['M12 2.5V21.5'] },
  '⿿': { mark: ['M8.5 3H3V12M3 7H7'], accent: ['M15.5 21H21V12M21 17H17', 'M11.5 3.2A8.8 8.8 0 0 1 20.6 10.5', 'M20.6 10.5l-2.5-2.3M20.6 10.5l1.6-3'], dot: [12, 12] },
  '〾': { part: [[5, 10, 19, 21]], accent: ['M3.5 5.5q2.125-2.5 4.25 0t4.25 0 4.25 0 4.25 0'] },
  '㇯': { part: [[3, 3, 21, 21]], hole: [8.5, 8.5, 18, 18], accent: ['M10.75 13.25H15.75'] },
};

function svgEl(tag, attrs) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}

function buildOperatorSvg(op) {
  const spec = OPERATOR_ICONS[op];
  if (!spec) return null;
  const svg = svgEl('svg', { viewBox: '0 0 24 24', class: 'ids-icon', 'data-op': op, 'aria-hidden': 'true', focusable: 'false' });
  for (const [x0, y0, x1, y1] of spec.part ?? []) {
    svg.append(svgEl('rect', { class: 'part', x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: '1.5' }));
  }
  if (spec.hole) {
    const [x0, y0, x1, y1] = spec.hole;
    svg.append(svgEl('rect', { class: 'hole', x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: '1' }));
  }
  if (spec.wrap) svg.append(svgEl('path', { class: 'wrap', d: spec.wrap }));
  for (const d of spec.dashed ?? []) svg.append(svgEl('path', { class: 'axis', d }));
  for (const d of spec.mark ?? []) svg.append(svgEl('path', { class: 'mark', d }));
  for (const d of spec.accent ?? []) svg.append(svgEl('path', { class: 'accent', d }));
  if (spec.dot) svg.append(svgEl('circle', { class: 'dot', cx: spec.dot[0], cy: spec.dot[1], r: '1.3' }));
  return svg;
}

export function renderIds(element, text) {
  const fragment = document.createDocumentFragment();
  let buffer = '';
  for (const char of text) {
    if (IDC.test(char)) {
      if (buffer) fragment.append(document.createTextNode(buffer));
      buffer = '';
      const span = document.createElement('span');
      span.className = 'idc';
      const svg = buildOperatorSvg(char);
      if (svg) {
        const raw = document.createElement('span');
        raw.className = 'idc-raw';
        raw.textContent = char;
        span.append(svg, raw);
      } else {
        span.textContent = char;
      }
      fragment.append(span);
    } else {
      buffer += char;
    }
  }
  if (buffer) fragment.append(document.createTextNode(buffer));
  element.replaceChildren(fragment);
}
