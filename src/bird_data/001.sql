CREATE TABLE species(
 id INTEGER PRIMARY KEY, stable_key TEXT NOT NULL UNIQUE, ko TEXT NOT NULL,
 scientific TEXT NOT NULL, english TEXT NOT NULL DEFAULT '', aliases TEXT NOT NULL DEFAULT '[]',
 state TEXT NOT NULL CHECK(state IN ('active','resolved','draft','disabled')),
 created TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE mappings(
 species_id INTEGER PRIMARY KEY REFERENCES species, taxon_id INTEGER NOT NULL UNIQUE,
 name TEXT NOT NULL, evidence TEXT NOT NULL, checked TEXT NOT NULL);
CREATE TABLE assets(
 id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE, size INTEGER NOT NULL, format TEXT NOT NULL,
 width INTEGER NOT NULL, height INTEGER NOT NULL, phash TEXT NOT NULL,
 blur REAL NOT NULL, exposure REAL NOT NULL, created TEXT NOT NULL);
CREATE TABLE provenance(
 id TEXT PRIMARY KEY, asset TEXT NOT NULL REFERENCES assets, source TEXT NOT NULL,
 external_id TEXT NOT NULL, observation TEXT, label TEXT NOT NULL, species_id INTEGER REFERENCES species,
 scene TEXT NOT NULL, license TEXT NOT NULL, author TEXT NOT NULL, url TEXT NOT NULL,
 observed TEXT, region TEXT, meta TEXT NOT NULL, domain TEXT NOT NULL,
 checked TEXT NOT NULL, blocked INTEGER NOT NULL DEFAULT 0, UNIQUE(source,external_id));
CREATE INDEX obs_group ON provenance(source,observation);
CREATE INDEX asset_sources ON provenance(asset);
CREATE TABLE observations(source TEXT NOT NULL, observation TEXT NOT NULL, asset TEXT NOT NULL REFERENCES assets,
 PRIMARY KEY(source,observation,asset));
CREATE TABLE rights_events(id INTEGER PRIMARY KEY, source TEXT NOT NULL, external_id TEXT NOT NULL,
 detail TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE groups(asset TEXT PRIMARY KEY REFERENCES assets, gid TEXT NOT NULL);
CREATE INDEX group_lookup ON groups(gid);
CREATE TABLE links(a TEXT REFERENCES assets,b TEXT REFERENCES assets,reason TEXT NOT NULL,
 created TEXT NOT NULL,PRIMARY KEY(a,b,reason));
CREATE TABLE similar(a TEXT REFERENCES assets,b TEXT REFERENCES assets,distance INTEGER NOT NULL,
 status TEXT NOT NULL DEFAULT 'pending',PRIMARY KEY(a,b));
CREATE TABLE annotations(id INTEGER PRIMARY KEY, asset TEXT NOT NULL REFERENCES assets,
 parent INTEGER REFERENCES annotations, species_id INTEGER REFERENCES species,
 presence TEXT NOT NULL, scene TEXT NOT NULL, status TEXT NOT NULL, origin TEXT NOT NULL,
 reviewer TEXT NOT NULL, reason TEXT NOT NULL, provenance_id TEXT REFERENCES provenance, created TEXT NOT NULL);
CREATE TRIGGER immutable_annotation BEFORE UPDATE ON annotations BEGIN SELECT RAISE(ABORT,'immutable annotation'); END;
CREATE TRIGGER keep_annotation BEFORE DELETE ON annotations BEGIN SELECT RAISE(ABORT,'immutable annotation'); END;
CREATE TABLE heads(asset TEXT PRIMARY KEY REFERENCES assets, annotation INTEGER NOT NULL UNIQUE REFERENCES annotations);
CREATE INDEX annotation_status ON annotations(status,asset);
CREATE TABLE holdouts(lineage TEXT NOT NULL, asset TEXT NOT NULL REFERENCES assets, split TEXT NOT NULL,
 reason TEXT NOT NULL, version TEXT NOT NULL, created TEXT NOT NULL, PRIMARY KEY(lineage,asset));
CREATE TABLE holdout_species(lineage TEXT NOT NULL,species_id INTEGER NOT NULL REFERENCES species,
 reason TEXT NOT NULL,created TEXT NOT NULL,PRIMARY KEY(lineage,species_id));
CREATE TABLE datasets(id TEXT PRIMARY KEY,type TEXT NOT NULL,version TEXT NOT NULL,lineage TEXT NOT NULL,
 parent TEXT REFERENCES datasets,status TEXT NOT NULL,digest TEXT NOT NULL,checksums_hash TEXT NOT NULL,
 created TEXT NOT NULL,updated TEXT NOT NULL,UNIQUE(type,version));
CREATE TABLE members(dataset TEXT REFERENCES datasets,asset TEXT REFERENCES assets,
 annotation INTEGER NOT NULL REFERENCES annotations,provenance_id TEXT NOT NULL REFERENCES provenance,
 split TEXT NOT NULL,gid TEXT NOT NULL,label TEXT NOT NULL,class_index INTEGER NOT NULL,
 PRIMARY KEY(dataset,asset));
CREATE INDEX historical_split ON members(asset,split);
CREATE TABLE classes(dataset TEXT REFERENCES datasets,class_index INTEGER NOT NULL,label TEXT NOT NULL,
 species_id INTEGER REFERENCES species,PRIMARY KEY(dataset,class_index),UNIQUE(dataset,label));
CREATE TABLE jobs(id TEXT PRIMARY KEY,query TEXT NOT NULL,cursor TEXT,status TEXT NOT NULL,
 error TEXT,created TEXT NOT NULL,updated TEXT NOT NULL);
CREATE TABLE items(job TEXT REFERENCES jobs,external_id TEXT NOT NULL,candidate TEXT NOT NULL,
 status TEXT NOT NULL,attempts INTEGER NOT NULL DEFAULT 0,error TEXT,asset TEXT REFERENCES assets,
 PRIMARY KEY(job,external_id));
CREATE INDEX pending_items ON items(job,status);
CREATE TABLE job_observations(job TEXT NOT NULL,external_id TEXT NOT NULL,observation TEXT NOT NULL,
 PRIMARY KEY(job,external_id,observation),FOREIGN KEY(job,external_id) REFERENCES items(job,external_id));
