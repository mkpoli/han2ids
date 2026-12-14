-- Every handwriting drawing submitted from /ocr/ Draw mode, kept lean without AUTOINCREMENT
-- or extra write-amplifying indexes so inserts stay cheap on D1.
CREATE TABLE IF NOT EXISTS drawings (
  id INTEGER PRIMARY KEY,
  at TEXT NOT NULL,           -- ISO 8601 timestamp
  session TEXT,               -- random browser UUID from localStorage
  dialect TEXT,               -- 'zitools' or 'raw'
  predicted TEXT,             -- top predicted IDS from the model
  picked TEXT,                -- IDS the reader selected/copied/opened, if any
  place INTEGER,              -- candidate rank (0-based)
  strokes TEXT NOT NULL,      -- JSON: [[[x, y], ...], ...] normalized [0..1] to the pad
  stroke_count INTEGER NOT NULL,
  times TEXT,                 -- JSON: [[t0, t1, ...], ...] ms relative to drawing start
  pressure TEXT,              -- JSON: [[p0, p1, ...], ...] where reported
  pointer TEXT,               -- mouse, pen, or touch
  width INTEGER,
  height INTEGER,
  locale TEXT
);
