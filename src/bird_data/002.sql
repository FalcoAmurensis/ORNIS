CREATE TABLE IF NOT EXISTS bird_crops(
 id TEXT PRIMARY KEY,
 asset TEXT NOT NULL REFERENCES assets(id),
 policy_id TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('detected_single','detected_multiple','no_detection')),
 boxes TEXT NOT NULL,
 crop_xyxy TEXT,
 path TEXT,
 sha256 TEXT,
 evidence_sha256 TEXT NOT NULL,
 UNIQUE(asset,policy_id),
 CHECK((status='no_detection' AND crop_xyxy IS NULL AND path IS NULL AND sha256 IS NULL)
    OR (status!='no_detection' AND crop_xyxy IS NOT NULL AND path IS NOT NULL AND sha256 IS NOT NULL))
);
