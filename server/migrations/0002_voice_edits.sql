-- Prosode Generation-2 Cloud Edit Capture & Iterative Voice Retraining
-- Tracks per-voice generation number and stores human/agent edits to generated drafts
-- so recurring phrasing tics can be trained out in Generation 2+ retrains.

ALTER TABLE voices ADD COLUMN generation INTEGER NOT NULL DEFAULT 1;

CREATE TABLE IF NOT EXISTS voice_edits (
  id TEXT PRIMARY KEY,
  voice_id TEXT NOT NULL REFERENCES voices(id) ON DELETE CASCADE,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  generation INTEGER NOT NULL DEFAULT 1,
  request_id TEXT,
  verdict TEXT NOT NULL DEFAULT 'edited', -- 'edited' | 'approved' | 'rejected'
  notes_text TEXT,
  original_draft TEXT NOT NULL,
  edited_text TEXT NOT NULL,
  edit_note TEXT,
  source TEXT NOT NULL DEFAULT 'mcp', -- 'mcp' | 'playground' | 'api'
  consumed_in_generation INTEGER,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_voice_edits_voice_pending
  ON voice_edits(voice_id, consumed_in_generation, created_at);
CREATE INDEX IF NOT EXISTS idx_voice_edits_user_created
  ON voice_edits(user_id, created_at);
