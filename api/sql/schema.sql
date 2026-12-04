-- Stress Buddies: answer events, same shape as the public datasets
-- (user_id, concept_id, timestamp, correct, response_time).
-- The API creates this table itself (SQLAlchemy); this file is for docker-compose / psql users.

CREATE TABLE IF NOT EXISTS answer_events (
    id            BIGSERIAL PRIMARY KEY,
    user_id       VARCHAR(64)      NOT NULL,
    concept_id    VARCHAR(128)     NOT NULL,
    "timestamp"   TIMESTAMPTZ      NOT NULL,
    correct       BOOLEAN          NOT NULL,
    response_time DOUBLE PRECISION,              -- seconds; NULL if unknown
    source        VARCHAR(32)      NOT NULL DEFAULT 'quiz'   -- quiz / flashcard / import
);

CREATE INDEX IF NOT EXISTS ix_answer_events_user_time    ON answer_events (user_id, "timestamp");
CREATE INDEX IF NOT EXISTS ix_answer_events_concept_time ON answer_events (concept_id, "timestamp");

-- Export in the training format (Phase 4 retraining):
-- COPY (SELECT user_id, concept_id, "timestamp", correct::int, response_time
--       FROM answer_events ORDER BY "timestamp") TO STDOUT WITH CSV HEADER;

-- Phase 1b: mood brain. Mood tracking is opt-in; DELETE /mood removes a user's rows below.
CREATE TABLE IF NOT EXISTS user_settings (
    user_id       VARCHAR(64)      PRIMARY KEY,
    mood_tracking BOOLEAN          NOT NULL DEFAULT FALSE,   -- opt-in
    timezone      VARCHAR(64)      NOT NULL DEFAULT 'Asia/Taipei',
    exam_date     DATE,
    updated_at    TIMESTAMPTZ      NOT NULL
);

CREATE TABLE IF NOT EXISTS mood_checkins (
    id            BIGSERIAL PRIMARY KEY,
    user_id       VARCHAR(64)      NOT NULL,
    "timestamp"   TIMESTAMPTZ      NOT NULL,
    energy        SMALLINT         NOT NULL,                 -- 1-5
    stress        SMALLINT         NOT NULL                  -- 1-5
);
CREATE INDEX IF NOT EXISTS ix_mood_checkins_user_time ON mood_checkins (user_id, "timestamp");

-- the mood state read from a chat message; the message text itself is never stored
CREATE TABLE IF NOT EXISTS mood_signals (
    id            BIGSERIAL PRIMARY KEY,
    user_id       VARCHAR(64)      NOT NULL,
    "timestamp"   TIMESTAMPTZ      NOT NULL,
    source        VARCHAR(16)      NOT NULL DEFAULT 'text',
    state         VARCHAR(16)      NOT NULL,                 -- motivated / okay / tired / stressed / frustrated
    confidence    DOUBLE PRECISION NOT NULL,
    distress      BOOLEAN          NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS ix_mood_signals_user_time ON mood_signals (user_id, "timestamp");

-- Phase 2: lecture PDFs, searchable chunks (pgvector), concepts and quiz questions.
-- DELETE /documents/{id} removes a document's rows below; answer_events are kept (learning history).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id            BIGSERIAL PRIMARY KEY,
    user_id       VARCHAR(64)      NOT NULL,
    course        VARCHAR(64)      NOT NULL,                 -- concept ids start with '<course>:'
    title         VARCHAR(256)     NOT NULL,
    filename      VARCHAR(256)     NOT NULL,
    sha256        VARCHAR(64)      NOT NULL,                 -- same file uploaded twice -> same document
    n_pages       INTEGER          NOT NULL,
    embedder      VARCHAR(64)      NOT NULL,                 -- model that made doc_chunks.embedding
    info          JSON             NOT NULL,                 -- warnings, pages without text, languages
    created_at    TIMESTAMPTZ      NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_documents_user ON documents (user_id, created_at);

-- one page (or part of a long page) of a PDF; the PDF file itself is not stored
CREATE TABLE IF NOT EXISTS doc_chunks (
    id            BIGSERIAL PRIMARY KEY,
    document_id   BIGINT           NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index   INTEGER          NOT NULL,
    page          INTEGER          NOT NULL,                 -- cited as "p. <page>"
    heading       TEXT             NOT NULL,
    text          TEXT             NOT NULL,
    lang          VARCHAR(8)       NOT NULL,                 -- en / zh / mixed
    embedding     VECTOR           NOT NULL                  -- searched with <=> (cosine distance)
);
CREATE INDEX IF NOT EXISTS ix_doc_chunks_document ON doc_chunks (document_id, chunk_index);
-- No HNSW index on purpose: search is filtered to one user's documents (a few thousand rows at most),
-- where an exact scan is fast and never misses a row. Add one (with a fixed dimension) at larger scale.

CREATE TABLE IF NOT EXISTS doc_concepts (
    id            BIGSERIAL PRIMARY KEY,
    document_id   BIGINT           NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    concept_id    VARCHAR(128)     NOT NULL,                 -- same ids as answer_events.concept_id
    name          VARCHAR(256)     NOT NULL,
    pages         JSON             NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_doc_concepts_document ON doc_concepts (document_id);
CREATE INDEX IF NOT EXISTS ix_doc_concepts_concept ON doc_concepts (concept_id);

CREATE TABLE IF NOT EXISTS quiz_questions (
    id            BIGSERIAL PRIMARY KEY,
    document_id   BIGINT           NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    page          INTEGER          NOT NULL,
    concept_id    VARCHAR(128)     NOT NULL,
    kind          VARCHAR(8)       NOT NULL,                 -- mcq / short
    question      TEXT             NOT NULL,
    options       JSON             NOT NULL,                 -- 4 options for mcq, [] for short
    answer_index  INTEGER,                                   -- mcq only
    answer        TEXT             NOT NULL,
    explanation   TEXT             NOT NULL,
    lang          VARCHAR(8)       NOT NULL,
    source        VARCHAR(16)      NOT NULL,                 -- claude / rules
    created_at    TIMESTAMPTZ      NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_quiz_questions_document ON quiz_questions (document_id);
CREATE INDEX IF NOT EXISTS ix_quiz_questions_concept ON quiz_questions (concept_id);

-- which question an answer event came from (so the next quiz doesn't repeat itself)
CREATE TABLE IF NOT EXISTS quiz_attempts (
    id            BIGSERIAL PRIMARY KEY,
    user_id       VARCHAR(64)      NOT NULL,
    question_id   BIGINT           NOT NULL REFERENCES quiz_questions (id) ON DELETE CASCADE,
    event_id      BIGINT           NOT NULL,                 -- answer_events.id
    correct       BOOLEAN          NOT NULL,
    "timestamp"   TIMESTAMPTZ      NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_quiz_attempts_user_time ON quiz_attempts (user_id, "timestamp");
CREATE INDEX IF NOT EXISTS ix_quiz_attempts_question ON quiz_attempts (question_id);

-- accounts (Phase 3, M10): user_id = the username every other table uses
CREATE TABLE IF NOT EXISTS users (
    user_id        VARCHAR(64)     PRIMARY KEY,
    name           VARCHAR(64)     NOT NULL,
    password_hash  VARCHAR(256)    NOT NULL,                 -- scrypt$n$r$p$salt$hash
    created_at     TIMESTAMPTZ     NOT NULL
);

-- sign-in tokens, one per device; only the SHA-256 of the token is stored
CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash     VARCHAR(64)     PRIMARY KEY,
    user_id        VARCHAR(64)     NOT NULL,
    created_at     TIMESTAMPTZ     NOT NULL,
    expires_at     TIMESTAMPTZ     NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_auth_tokens_user ON auth_tokens (user_id);

-- beta feedback (Phase 4): was the buddy helpful? annoying? too casual?
CREATE TABLE IF NOT EXISTS feedback (
    id             BIGSERIAL       PRIMARY KEY,
    user_id        VARCHAR(64)     NOT NULL,
    "timestamp"    TIMESTAMPTZ     NOT NULL,
    helpful        SMALLINT,                                 -- 1-5
    annoying       SMALLINT,                                 -- 1-5
    tone           VARCHAR(16),                              -- too_casual / just_right / too_formal
    comment        TEXT            NOT NULL,
    lang           VARCHAR(8)
);
CREATE INDEX IF NOT EXISTS ix_feedback_user ON feedback (user_id, "timestamp");

-- the coach's study suggestions (Phase 4c), for the bandit: what it saw, what the rule picked, what was shown
-- and with what probability. mood is null unless the user opted in; DELETE /mood deletes the rows
CREATE TABLE IF NOT EXISTS coach_log (
    id             BIGSERIAL       PRIMARY KEY,
    user_id        VARCHAR(64)     NOT NULL,
    "timestamp"    TIMESTAMPTZ     NOT NULL,
    rule           SMALLINT        NOT NULL,                 -- coach.py rule 2-11
    rule_method    VARCHAR(32)     NOT NULL,
    method         VARCHAR(32)     NOT NULL,                 -- shown to the user
    propensity     DOUBLE PRECISION NOT NULL,                -- P(method) under the policy in use
    policy         VARCHAR(16)     NOT NULL,                 -- rules / bandit / explore
    context        JSON            NOT NULL                  -- mood, days_until_exam, trend, fading_concepts, local_hour
);
CREATE INDEX IF NOT EXISTS ix_coach_log_user_time ON coach_log (user_id, "timestamp");
