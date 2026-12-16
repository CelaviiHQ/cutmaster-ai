-- 0002_ai_usage.sql — what the model and speech-to-text calls cost (L9-E-009).
-- Additive and forward-only; un-prefixed because the OSS package owns it (SURFACE.md §5).
-- One row per call, written by whichever process made the call (the panel or the MCP server),
-- so both open the same file in WAL mode. `day` is the local date the call was made on.
-- `cost_estimate` is NULL when the provider has no price row; it is an estimate, never a bill.

create table if not exists ai_usage (
  id integer primary key,
  ts text not null default (datetime('now')),
  day text not null default (date('now', 'localtime')),
  run_id text,
  agent text,
  provider text,
  model text,
  input_tokens integer,
  output_tokens integer,
  frames integer,
  cost_estimate real,
  source text                      -- 'panel' | 'mcp' | 'cli'
);

create index if not exists idx_ai_usage_day on ai_usage (day);
create index if not exists idx_ai_usage_run_id on ai_usage (run_id);
