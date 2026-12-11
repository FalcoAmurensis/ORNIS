import json

from fastapi import HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from birdcam.common.device_settings import validate
from .store import encode


class Change(BaseModel):
    revision: int = Field(ge=0)
    values: dict


class Report(Change):
    status: Literal["active", "failed"]
    sources: list[str]
    last_frame: float | None = None
    error: str | None = Field(default=None, max_length=500)


def install(app, api, store, protected):
    path = api + "/devices/{device_id}/settings"

    def state(con, device_id):
        row = con.execute("SELECT * FROM device_settings WHERE device_id=?", (device_id,)).fetchone()
        if not row:
            return {"revision": 0, "values": None, "report": None}
        return {"revision": row["revision"], "values": json.loads(row["desired"] or "null"),
                "report": json.loads(row["report"] or "null")}

    @app.get(path, dependencies=protected)
    def read(device_id: str):
        with store.connect() as con:
            return state(con, device_id)

    @app.put(path, dependencies=protected)
    def change(device_id: str, body: Change):
        try:
            validate(body.values)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        with store.connect(write=True) as con:
            old = state(con, device_id)
            if not old["report"]:
                raise HTTPException(409, "장비가 원격 설정 지원을 보고하지 않았습니다.")
            if old["revision"] != body.revision:
                raise HTTPException(409, "다른 변경이 저장되었습니다. 설정을 다시 열어 주세요.")
            if body.values["capture.source"].split(":")[0] not in old["report"]["sources"]:
                raise HTTPException(422, "지원하지 않는 카메라 입력입니다.")
            con.execute("UPDATE device_settings SET revision=revision+1, desired=? WHERE device_id=?",
                        (encode(body.values), device_id))
            return state(con, device_id)

    @app.put(path + "/report", dependencies=protected)
    def report(device_id: str, body: Report):
        with store.connect(write=True) as con:
            if not con.execute("SELECT 1 FROM devices WHERE device_id=?", (device_id,)).fetchone():
                raise HTTPException(404, "장비 등록 대기")
            old = state(con, device_id)
            if body.revision > old["revision"]:
                raise HTTPException(409, "unknown settings revision")
            con.execute("""INSERT INTO device_settings(device_id, report) VALUES(?,?)
                        ON CONFLICT(device_id) DO UPDATE SET report=excluded.report""",
                        (device_id, encode(body.model_dump())))
            return {"revision": old["revision"], "values": old["values"]}
