"""Create a fresh Atlas database or resimulate a recorded world into a new file."""

import argparse
import os
import sqlite3
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from .world_store import VERSION, WorldStore, unpack


def resimulate(source, target):
    src = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        src.execute("BEGIN")
        world = src.execute("SELECT * FROM world").fetchone()
        if not world:
            raise ValueError("원본 월드가 없습니다.")
        first = world[2]
        genesis = src.execute(
            "SELECT * FROM snapshots WHERE day=?", (first,)
        ).fetchone()
        end, original = src.execute("SELECT day,state FROM head").fetchone()
        if unpack(original)["version"] != VERSION:
            raise ValueError("원본 생성기 버전이 필요합니다.")
        with target.db(True) as db:
            db.execute("INSERT INTO world VALUES(?,?,?,?)", world)
            db.execute("INSERT INTO snapshots VALUES(?,?,?)", genesis)
            db.execute("INSERT INTO head VALUES(1,?,?)", (first, genesis[2]))
            db.executemany(
                "INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?)",
                src.execute("SELECT * FROM events WHERE id<=?", (genesis[1],)),
            )
            for table in ("visits", "visit_times", "conditions", "materials"):
                for record in src.execute("SELECT * FROM " + table):
                    db.execute(
                        "INSERT INTO "
                        + table
                        + " VALUES("
                        + ",".join("?" for _ in record)
                        + ")",
                        record,
                    )
        events = src.execute(
            """SELECT day,type,delta,cause FROM events WHERE id>? AND
            type IN ('CONFIG_CHANGED','MANUAL_EDIT_APPLIED') ORDER BY id""",
            (genesis[1],),
        )
        for day, kind, blob, cause in events:
            delta = unpack(blob)
            if kind == "CONFIG_CHANGED":
                action, data = "config", delta["config"]
            elif "manual" in delta:
                action, data = "manual", delta["manual"]
            else:
                obj = next(iter(delta["artifacts"].values()))
                action, data = (
                    "object",
                    {"id": obj["artifact_id"], "overrides": obj["overrides"]},
                )
            if cause.startswith("operator "):
                target.advance(day - 1)
                target.schedule(action, data, day, cause.removeprefix("operator "))
            else:
                target.advance(day)
                target.change(action, data)
        target.advance(end)
        if target.state() != unpack(original):
            raise ValueError("재시뮬레이션 결과가 원본과 다릅니다.")
        with target.db(True) as db:
            db.executemany(
                "INSERT INTO commands VALUES(?,?,?,?,?)",
                src.execute("SELECT * FROM commands ORDER BY id"),
            )
    finally:
        src.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="New SQLite file")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--replay", type=Path)
    group.add_argument("--reset-seed", type=int)
    cli.add_argument("--date", type=date.fromisoformat, default=date.today())
    args = cli.parse_args()
    if args.output.exists():
        cli.error("출력 파일이 이미 존재합니다.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        tmp = Path(work) / "world.sqlite"
        target = WorldStore(tmp)
        if args.replay:
            resimulate(args.replay, target)
        else:
            target.create(args.reset_seed, args.date.toordinal())
        with sqlite3.connect(tmp) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.close()
        os.link(tmp, args.output)


if __name__ == "__main__":
    main()
