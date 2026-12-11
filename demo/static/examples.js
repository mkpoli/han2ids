// Curated example inputs organized by genre.
// Every labelKey is defined in i18n.js across all supported locales.

export const GENRES = [
  { id: 'unseen', labelKey: 'genre.unseen' },
  { id: 'printed', labelKey: 'genre.printed' },
  { id: 'historical', labelKey: 'genre.historical' },
  { id: 'handwriting', labelKey: 'genre.handwriting' },
  { id: 'sheets', labelKey: 'genre.sheets' },
];

export const EXAMPLES = [
  // Unseen: non-Unicode compositions + Ext-G/H characters absent from training
  { genre: 'unseen', file: 'unseen-novel-fire-ice.png', fileLabel: '⿰火氷-unseen.png', labelKey: 'sample.unseenFireIce', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-novel-rain-dragon.png', fileLabel: '⿱雨龍-unseen.png', labelKey: 'sample.unseenRainDragon', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-biang.png', fileLabel: '𰻞-extg.png', labelKey: 'sample.unseenBiang', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-taito.png', fileLabel: '𱍐-extg.png', labelKey: 'sample.unseenTaito', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-exth.png', fileLabel: '𱠀-exth.png', labelKey: 'sample.unseenExtH', lang: 'zh-Hani' },

  // Printed: clean modern faces, Ext-B, sans, kai, inverted
  { genre: 'printed', file: 'sample-yi.png', fileLabel: '疑.png', labelKey: 'drop.sample', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-chuan.png', fileLabel: '川.png', text: '川', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-yu.png', fileLabel: '鬱.png', text: '鬱', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-extb.png', fileLabel: '𪚥-extb.png', labelKey: 'drop.extb', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-sans.png', fileLabel: '漢-sans.png', labelKey: 'drop.sans', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-kai.png', fileLabel: '道-kai.png', labelKey: 'drop.kai', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-inverted.png', fileLabel: '龍-inverted.png', labelKey: 'drop.inverted', lang: 'zh-Hani' },

  // Historical: woodblock, 1901 letterpress/Ming crop, degraded scan
  { genre: 'historical', file: 'glyph-woodblock.png', fileLabel: '勅-woodblock.png', labelKey: 'drop.woodblock', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-ming-1901.png', fileLabel: '行-1901-atlas.png', labelKey: 'sample.histMing1901', lang: 'zh-Hani' },
  { genre: 'historical', file: 'glyph-zhao-scan.png', fileLabel: '照-scan.png', labelKey: 'drop.scan', lang: 'zh-Hani' },

  // Handwriting: brush-pen stroke render + 1798 running hand crop from Glyph Atlas
  { genre: 'handwriting', file: 'glyph-handwriting.png', fileLabel: '客-handwriting.png', labelKey: 'drop.handwriting', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hist-running-1798.png', fileLabel: '海-1798-running.png', labelKey: 'sample.histRunning1798', lang: 'zh-Hani' },

  // Multi-glyph sheets
  { genre: 'sheets', file: 'sheet-historical.png', fileLabel: 'sheet-historical.png', labelKey: 'sample.histSheet' },
  { genre: 'sheets', file: 'sheet-grid.png', fileLabel: 'sheet-grid.png', labelKey: 'drop.sheet' },
  { genre: 'sheets', file: 'sheet-row.png', fileLabel: 'sheet-row.png', labelKey: 'drop.rowSheet' },
];
