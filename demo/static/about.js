import { initTheme } from './theme.js';
import { createLanguage } from './language.js';

function syncTableLabels() {
  for (const table of document.querySelectorAll('.table-stack')) {
    [...table.querySelectorAll('thead th')].forEach((th, index) => {
      table.style.setProperty(`--label-${index + 1}`, JSON.stringify(th.textContent.trim()));
    });
  }
}

initTheme();
createLanguage({ onTranslationsChanged: syncTableLabels }).start();
