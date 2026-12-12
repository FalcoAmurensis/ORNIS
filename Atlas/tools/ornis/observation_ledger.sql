-- ORNIS Observation Ledger schema v1 — design draft
-- Design doc: docs/observation-ledger.md
--
-- Rules
-- * All instants are UTC Unix epoch milliseconds as INTEGER (`*_ms`), like the Atlas API start/end.
-- * local_day is the Gregorian ordinal of the date in the site time zone, like Atlas day (1970-01-01 = 719163).
-- * Only `ledger` holds source facts. Every other table is derived by replaying the ledger in order.
-- * Every table is insert-only. For past knowledge, filter with `seq <= :k` first, then compute.
--   If a derived table must change, rebuild it into a new file.
-- * One write transaction = one batch = one recorded_ms. Knowledge points are cut only at batch ends.
-- * Connect with `PRAGMA foreign_keys=ON` and `PRAGMA journal_mode=WAL`. Requires SQLite 3.37+ (STRICT).

CREATE TABLE IF NOT EXISTS meta(
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) STRICT;
-- schema_version=1, ledger_id=<uuid4>, created_ms=<int>

------------------------------------------------------------------------------
-- 1. Ledger: what the ledger learned, and when
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ledger(
    seq            INTEGER PRIMARY KEY,   -- knowledge order; always increases, never reused
    batch          INTEGER NOT NULL,      -- commit number; same for all rows of one transaction
    recorded_ms    INTEGER NOT NULL,      -- knowledge time = max(wall_ms, previous recorded_ms)
    wall_ms        INTEGER NOT NULL,      -- raw server clock at write time (to diagnose clock steps)
    kind           TEXT    NOT NULL CHECK(kind IN (
                       'site', 'observation', 'interpretation',
                       'coverage', 'environment', 'annotation')),
    subject        TEXT    NOT NULL,      -- observation_id, device_id, site_id, ...
    site_id        TEXT,
    valid_from_ms  INTEGER,               -- real-world time the fact refers to
    valid_to_ms    INTEGER,
    source         TEXT    NOT NULL,      -- birdcam | kma | manual; migration uses the same values
    source_key     TEXT    NOT NULL,      -- permanent key within the source; basis for idempotent re-import
    source_ms      INTEGER,               -- time the source recorded it (Edge created_at, reviewed_at, ...)
    payload        TEXT    NOT NULL CHECK(json_valid(payload)),
    payload_sha256 TEXT    NOT NULL CHECK(length(payload_sha256) = 64),
    UNIQUE(source, source_key),
    CHECK(valid_to_ms IS NULL OR valid_from_ms IS NULL OR valid_to_ms >= valid_from_ms)
) STRICT;
CREATE INDEX IF NOT EXISTS ledger_recorded ON ledger(recorded_ms, seq);
CREATE INDEX IF NOT EXISTS ledger_batch    ON ledger(batch, seq);
CREATE INDEX IF NOT EXISTS ledger_subject  ON ledger(subject, seq);

CREATE TRIGGER IF NOT EXISTS ledger_no_update BEFORE UPDATE ON ledger
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS ledger_no_delete BEFORE DELETE ON ledger
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
-- batch and recorded_ms never go below the previous row; rows in one batch share recorded_ms.
CREATE TRIGGER IF NOT EXISTS ledger_ordered BEFORE INSERT ON ledger
WHEN EXISTS (
    SELECT 1 FROM (SELECT batch, recorded_ms FROM ledger ORDER BY seq DESC LIMIT 1) last
    WHERE NEW.batch < last.batch
       OR NEW.recorded_ms < last.recorded_ms
       OR (NEW.batch = last.batch AND NEW.recorded_ms <> last.recorded_ms)
)
BEGIN SELECT RAISE(ABORT, 'batch and recorded_ms must not go backwards'); END;

------------------------------------------------------------------------------
-- 2. Sites. Currently one fixed site ('home'); multiple sites and device placement history are P3.
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sites(
    site_id TEXT PRIMARY KEY CHECK(site_id GLOB '[a-z0-9]*' AND length(site_id) <= 64),
    name    TEXT NOT NULL,
    tz      TEXT NOT NULL DEFAULT 'Asia/Seoul',
    kma_nx  INTEGER,                      -- KMA weather grid X/Y
    kma_ny  INTEGER,
    seq     INTEGER NOT NULL UNIQUE REFERENCES ledger(seq)
) STRICT;

------------------------------------------------------------------------------
-- 3. Visits (observations): the original facts reported by Edge. Time fixes live in interpretations.
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS observations(
    observation_id   TEXT    PRIMARY KEY,  -- Edge UUID
    device_id        TEXT    NOT NULL,
    raw_started_ms   INTEGER NOT NULL,     -- first detection, as reported by Edge
    raw_ended_ms     INTEGER NOT NULL,     -- last detection, as reported by Edge
    model_species_id TEXT,                 -- model's original guess; NULL if below threshold
    model_confidence REAL    NOT NULL,
    top_k            TEXT    NOT NULL CHECK(json_valid(top_k)),
    detector         TEXT    NOT NULL,     -- model_id@version
    classifier       TEXT    NOT NULL,
    frame_count      INTEGER NOT NULL CHECK(frame_count >= 1),
    media_ref        TEXT,                 -- BirdCam server image_path; the JPEG is not copied
    media_sha256     TEXT,
    edge_created_ms  INTEGER NOT NULL,
    time_flags       INTEGER NOT NULL DEFAULT 0,
        -- 1: raw_started_ms more than 5 min after recorded_ms (device clock ahead)
        -- 2: before 2026-01-01 (clock probably reset)
        -- 4: edge_created_ms < raw_ended_ms (created before the visit ended)
    seq              INTEGER NOT NULL UNIQUE REFERENCES ledger(seq),
    CHECK(raw_ended_ms >= raw_started_ms)
) STRICT;

------------------------------------------------------------------------------
-- 4. Interpretations: how a visit is counted (when, where, which species) at each knowledge point.
--    Each revision copies every value, so as-of queries read only this table.
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS interpretations(
    observation_id TEXT    NOT NULL REFERENCES observations,
    rev            INTEGER NOT NULL CHECK(rev >= 1),
    basis          TEXT    NOT NULL CHECK(basis IN ('model', 'review', 'time_fix')),
    verdict        TEXT    NOT NULL CHECK(verdict IN (
                       'model', 'approved', 'corrected', 'misclassified', 'non_bird')),
    species_id     TEXT,                  -- species settled by this revision (birdcam:<key>)
    site_id        TEXT    NOT NULL REFERENCES sites,
    started_ms     INTEGER NOT NULL,      -- real-world time after any fix
    ended_ms       INTEGER NOT NULL,
    local_day      INTEGER NOT NULL,      -- site-local date of started_ms
    time_valid     INTEGER NOT NULL CHECK(time_valid IN (0, 1)),
    decided_ms     INTEGER NOT NULL,      -- model: Edge created_at; review: reviewed_at; time fix: entry time
    note           TEXT,
    seq            INTEGER NOT NULL UNIQUE REFERENCES ledger(seq),
    counted        INTEGER GENERATED ALWAYS AS (
                       species_id IS NOT NULL AND time_valid = 1
                       AND verdict IN ('model', 'approved', 'corrected')
                   ) VIRTUAL,
    PRIMARY KEY(observation_id, rev),
    CHECK(ended_ms >= started_ms),
    CHECK(verdict <> 'corrected' OR species_id IS NOT NULL),
    CHECK(verdict NOT IN ('misclassified', 'non_bird') OR species_id IS NULL)
) STRICT;
CREATE INDEX IF NOT EXISTS interpretations_asof ON interpretations(observation_id, seq);
CREATE INDEX IF NOT EXISTS interpretations_time ON interpretations(site_id, started_ms);

------------------------------------------------------------------------------
-- 5. Coverage: tells "no visits" apart from "camera was not watching".
--    Heartbeats come from the upload thread, not the camera loop, so they are not stored here.
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS coverage(
    site_id          TEXT    NOT NULL REFERENCES sites,
    device_id        TEXT,                -- NULL = manual verdict for the whole site
    local_day        INTEGER NOT NULL,    -- spans are split at site-local day boundaries
    valid_from_ms    INTEGER NOT NULL,
    valid_to_ms      INTEGER NOT NULL,
    state            TEXT    NOT NULL CHECK(state IN ('online', 'offline', 'unknown')),
    basis            TEXT    NOT NULL CHECK(basis IN ('capture', 'manual')),
    frames_expected  INTEGER,
    frames_processed INTEGER,
    seq              INTEGER NOT NULL UNIQUE REFERENCES ledger(seq),
    CHECK(valid_to_ms > valid_from_ms),
    CHECK(basis = 'manual' OR (device_id IS NOT NULL AND frames_expected > 0))
) STRICT;
CREATE INDEX IF NOT EXISTS coverage_day ON coverage(site_id, local_day, seq);

------------------------------------------------------------------------------
-- 6. Environment time series (weather)
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS environment(
    site_id       TEXT    NOT NULL REFERENCES sites,
    provider      TEXT    NOT NULL,       -- kma-apihub-grid | kma-vilage-ncst
    observed_ms   INTEGER NOT NULL,       -- weather observation time
    temperature_c REAL,                   -- missing value (-999) stored as NULL
    wind_ms       REAL,
    precipitation TEXT CHECK(precipitation IN ('none', 'rain', 'snow', 'sleet', 'precip')),
    payload       TEXT    NOT NULL CHECK(json_valid(payload)),  -- original Atlas weather object
    seq           INTEGER NOT NULL UNIQUE REFERENCES ledger(seq),
    PRIMARY KEY(site_id, provider, observed_ms)
) STRICT;

------------------------------------------------------------------------------
-- Derived tables are insert-only too
------------------------------------------------------------------------------
CREATE TRIGGER IF NOT EXISTS observations_no_update BEFORE UPDATE ON observations
BEGIN SELECT RAISE(ABORT, 'projection is insert-only'); END;
CREATE TRIGGER IF NOT EXISTS observations_no_delete BEFORE DELETE ON observations
BEGIN SELECT RAISE(ABORT, 'projection is insert-only'); END;
CREATE TRIGGER IF NOT EXISTS interpretations_no_update BEFORE UPDATE ON interpretations
BEGIN SELECT RAISE(ABORT, 'projection is insert-only'); END;
CREATE TRIGGER IF NOT EXISTS interpretations_no_delete BEFORE DELETE ON interpretations
BEGIN SELECT RAISE(ABORT, 'projection is insert-only'); END;
CREATE TRIGGER IF NOT EXISTS coverage_no_update BEFORE UPDATE ON coverage
BEGIN SELECT RAISE(ABORT, 'projection is insert-only'); END;
CREATE TRIGGER IF NOT EXISTS coverage_no_delete BEFORE DELETE ON coverage
BEGIN SELECT RAISE(ABORT, 'projection is insert-only'); END;
CREATE TRIGGER IF NOT EXISTS environment_no_update BEFORE UPDATE ON environment
BEGIN SELECT RAISE(ABORT, 'projection is insert-only'); END;
CREATE TRIGGER IF NOT EXISTS environment_no_delete BEFORE DELETE ON environment
BEGIN SELECT RAISE(ABORT, 'projection is insert-only'); END;

------------------------------------------------------------------------------
-- 8. Importer cursors (the only mutable table: importer progress, not facts)
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS source_cursors(
    source     TEXT PRIMARY KEY,          -- 'birdcam:<birdcam db_id>'; one per database generation
    cursor     INTEGER NOT NULL,          -- BirdCam ledger_outbox.id
    updated_ms INTEGER NOT NULL
) STRICT;

------------------------------------------------------------------------------
-- Views for current knowledge. For past knowledge, filter by seq first (see the doc's as-of query).
------------------------------------------------------------------------------
CREATE VIEW IF NOT EXISTS interpretation_now AS
SELECT i.*
FROM interpretations i
WHERE i.rev = (SELECT max(rev) FROM interpretations WHERE observation_id = i.observation_id);

CREATE VIEW IF NOT EXISTS visits_now AS
SELECT i.observation_id, i.site_id, o.device_id, i.started_ms, i.ended_ms, i.local_day,
       i.species_id, i.verdict, i.rev, o.detector, o.classifier,
       o.seq AS first_known_seq, i.seq AS decided_seq
FROM interpretation_now i
JOIN observations o USING(observation_id)
WHERE i.counted;

-- Visit feed for the Atlas world. Each row means "as of seq, this visit counts as this species".
-- species_id NULL means not counted. If a visit appears more than once, its last row is current.
CREATE VIEW IF NOT EXISTS atlas_visit_feed AS
SELECT i.seq, l.batch, i.observation_id, i.site_id, i.local_day, i.started_ms, i.ended_ms,
       CASE WHEN i.counted THEN i.species_id END AS species_id,
       i.rev, i.basis, i.verdict
FROM interpretations i
JOIN ledger l USING(seq);
