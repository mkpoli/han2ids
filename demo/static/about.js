import { initTheme } from './theme.js';
import { createLanguage } from './language.js';

function syncTableLabels() {
  for (const table of document.querySelectorAll('.table-stack')) {
    [...table.querySelectorAll('thead th')].forEach((th, index) => {
      table.style.setProperty(`--label-${index + 1}`, JSON.stringify(th.textContent.trim()));
    });
  }
}

// An inlined figure takes the page's colours, fonts and translations; the <img> stays if it cannot load.
async function inlineFigure(img) {
  try {
    const response = await fetch(img.src);
    if (!response.ok) return;
    const svg = new DOMParser().parseFromString(await response.text(), 'image/svg+xml').documentElement;
    if (svg.localName !== 'svg') return;
    svg.querySelector('title')?.remove();
    svg.setAttribute('aria-labelledby', img.dataset.caption);
    svg.style.maxInlineSize = `${svg.viewBox.baseVal.width}px`;
    img.replaceWith(document.importNode(svg, true));
  } catch {}
}

function initSegmentTips() {
  const tip = document.createElement('div');
  tip.className = 'figure-tip';
  tip.hidden = true;
  tip.innerHTML = '<span class="figure-tip-swatch"></span><span class="figure-tip-label"></span><span class="figure-tip-value"></span>';
  document.body.append(tip);
  const [swatch, label, value] = tip.children;
  const hide = () => { tip.hidden = true; };
  document.addEventListener('pointermove', event => {
    const segment = event.target.closest?.('.fig-seg');
    if (!segment) return hide();
    const figure = segment.closest('svg');
    swatch.style.background = getComputedStyle(segment).fill;
    label.textContent = `${figure.querySelector(`[data-legend="${segment.dataset.series}"]`).textContent} · ${segment.dataset.version}`;
    value.textContent = segment.dataset.value;
    tip.hidden = false;
    const { width, height } = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(event.clientX + 12, innerWidth - width - 8))}px`;
    tip.style.top = `${Math.max(8, event.clientY - height - 12)}px`;
  });
  document.addEventListener('scroll', hide, { capture: true, passive: true });
}

initTheme();
await Promise.all([...document.querySelectorAll('.about-figure img')].map(inlineFigure));
initSegmentTips();
createLanguage({ onTranslationsChanged: syncTableLabels }).start();
