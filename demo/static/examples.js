// Curated example inputs organized by genre (10 per genre).
// Every labelKey is defined in i18n.js across all supported locales.

export const GENRES = [
  { id: 'unseen', labelKey: 'genre.unseen' },
  { id: 'printed', labelKey: 'genre.printed' },
  { id: 'historical', labelKey: 'genre.historical' },
  { id: 'handwriting', labelKey: 'genre.handwriting' },
  { id: 'sheets', labelKey: 'genre.sheets' },
];

export const EXAMPLES = [
  // Unseen (10): 5 non-Unicode compositions + 5 Ext-G/H characters absent from training
  { genre: 'unseen', file: 'unseen-novel-fire-ice.png', fileLabel: '⿰火氷-unseen.png', labelKey: 'sample.unseenFireIce', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-novel-rain-dragon.png', fileLabel: '⿱雨龍-unseen.png', labelKey: 'sample.unseenRainDragon', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-novel-tree-fish.png', fileLabel: '⿰木魚-unseen.png', text: '⿰木魚', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-novel-mtn-moon.png', fileLabel: '⿱山月-unseen.png', text: '⿱山月', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-novel-water-bolt.png', fileLabel: '⿰水電-unseen.png', text: '⿰水電', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-biang.png', fileLabel: '𰻞-extg.png', labelKey: 'sample.unseenBiang', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-taito.png', fileLabel: '𱍐-extg.png', labelKey: 'sample.unseenTaito', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-exth.png', fileLabel: '𱠀-exth.png', labelKey: 'sample.unseenExtH', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-novel-gold-moon.png', fileLabel: '⿰金月-unseen.png', text: '⿰金月', lang: 'zh-Hani' },
  { genre: 'unseen', file: 'unseen-novel-bamboo-star.png', fileLabel: '⿱竹星-unseen.png', text: '⿱竹星', lang: 'zh-Hani' },

  // Printed (10): clean modern serif, sans, kai, Ext-B, inverted
  { genre: 'printed', file: 'sample-yi.png', fileLabel: '疑.png', text: '疑', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-chuan.png', fileLabel: '川.png', text: '川', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-ge.png', fileLabel: '葛.png', text: '葛', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-yu.png', fileLabel: '鬱.png', text: '鬱', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-gui.png', fileLabel: '龜.png', text: '龜', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-extb.png', fileLabel: '𪚥-extb.png', labelKey: 'drop.extb', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-sans.png', fileLabel: '漢-sans.png', labelKey: 'drop.sans', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-xiang-sans.png', fileLabel: '響-sans.png', text: '響', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-kai.png', fileLabel: '道-kai.png', labelKey: 'drop.kai', lang: 'zh-Hani' },
  { genre: 'printed', file: 'glyph-inverted.png', fileLabel: '龍-inverted.png', labelKey: 'drop.inverted', lang: 'zh-Hani' },

  // Historical (10): woodblock, scan, and 8 PDM-1.0 Glyph Atlas print crops
  { genre: 'historical', file: 'glyph-woodblock.png', fileLabel: '勅-woodblock.png', labelKey: 'drop.woodblock', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-ming-1901.png', fileLabel: '行-1901.png', labelKey: 'sample.histMing1901', lang: 'zh-Hani' },
  { genre: 'historical', file: 'glyph-zhao-scan.png', fileLabel: '照-scan.png', labelKey: 'drop.scan', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-atlas-1.png', fileLabel: '労-1931.png', text: '労 (1931)', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-atlas-2.png', fileLabel: '大-1928.png', text: '大 (1928)', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-atlas-3.png', fileLabel: '殺-1931.png', text: '殺 (1931)', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-atlas-4.png', fileLabel: '地-1885.png', text: '地 (1885)', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-atlas-5.png', fileLabel: '賜-1721.png', text: '賜 (1721)', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-atlas-6.png', fileLabel: '致-1931.png', text: '致 (1931)', lang: 'zh-Hani' },
  { genre: 'historical', file: 'hist-atlas-7.png', fileLabel: '術-1873.png', text: '術 (1873)', lang: 'zh-Hani' },

  // Handwriting (10): 4 brush/pen renders + 6 PDM-1.0 Glyph Atlas running/cursive crops
  { genre: 'handwriting', file: 'glyph-handwriting.png', fileLabel: '客-handwriting.png', labelKey: 'drop.handwriting', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hand-brush-sui.png', fileLabel: '邃-brush.png', text: '邃', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hand-brush-sui2.png', fileLabel: '綏-brush.png', text: '綏', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hand-pen-jiao.png', fileLabel: '嬌-pen.png', text: '嬌', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hist-running-1798.png', fileLabel: '海-1798.png', labelKey: 'sample.histRunning1798', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hand-atlas-1.png', fileLabel: '暗-cursive.png', text: '暗', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hand-atlas-2.png', fileLabel: '義-1798.png', text: '義 (1798)', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hand-atlas-3.png', fileLabel: '同-1834.png', text: '同 (1834)', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hand-atlas-4.png', fileLabel: '時-cursive.png', text: '時', lang: 'zh-Hani' },
  { genre: 'handwriting', file: 'hand-atlas-5.png', fileLabel: '此-cursive.png', text: '此', lang: 'zh-Hani' },

  // Multi-glyph sheets (10)
  { genre: 'sheets', file: 'sheet-historical.png', fileLabel: 'sheet-historical.png', labelKey: 'sample.histSheet' },
  { genre: 'sheets', file: 'sheet-grid.png', fileLabel: 'sheet-grid.png', labelKey: 'drop.sheet' },
  { genre: 'sheets', file: 'sheet-row.png', fileLabel: 'sheet-row.png', labelKey: 'drop.rowSheet' },
  { genre: 'sheets', file: 'sheet-col.png', fileLabel: 'sheet-col.png', labelKey: 'sample.colSheet' },
  { genre: 'sheets', file: 'sheet-3x3.png', fileLabel: 'sheet-3x3.png', labelKey: 'sample.grid3x3Sheet' },
  { genre: 'sheets', file: 'sheet-unseen.png', fileLabel: 'sheet-unseen.png', labelKey: 'sample.unseenSheet' },
  { genre: 'sheets', file: 'sheet-sans.png', fileLabel: 'sheet-sans.png', labelKey: 'sample.sansSheet' },
  { genre: 'sheets', file: 'sheet-kai.png', fileLabel: 'sheet-kai.png', labelKey: 'sample.kaiSheet' },
  { genre: 'sheets', file: 'sheet-scan.png', fileLabel: 'sheet-scan.png', labelKey: 'sample.scanSheet' },
  { genre: 'sheets', file: 'sheet-inverted.png', fileLabel: 'sheet-inverted.png', labelKey: 'sample.invertedSheet' },
];
