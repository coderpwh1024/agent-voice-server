CREATE TABLE IF NOT EXISTS app_runs (
    run_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE app_runs ADD COLUMN IF NOT EXISTS langfuse_trace_id VARCHAR(32)
    CONSTRAINT ck_app_runs_langfuse_trace_id
    CHECK (langfuse_trace_id ~ '^[0-9a-f]{32}$' AND langfuse_trace_id <> repeat('0', 32));
COMMENT ON COLUMN app_runs.langfuse_trace_id IS
    '本轮实际指定或继承的 Langfuse 追踪号。旧记录或未启用追踪时留空，不从运行号推算。';

CREATE INDEX IF NOT EXISTS app_runs_user_created ON app_runs(user_id, created_at DESC);
