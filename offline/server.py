import os
import uuid
import zipfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from .memory import Library

root = Path(
    os.getenv("STRUCTQA_HOME", Path(__file__).resolve().parents[1] / "local_data")
)
lib = Library(root / "library.sqlite")
app = FastAPI(docs_url=None, redoc_url=None)


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.headers.get("host", "").split(":")[0] not in (
        "127.0.0.1",
        "localhost",
        "testserver",
    ) or (request.method == "POST" and request.headers.get("x-local") != "1"):
        return HTMLResponse("Local only", 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'"
    )
    return response


@app.get("/")
def index():
    return HTMLResponse(
        Path(__file__).with_name("index.html").read_text(encoding="utf8")
    )


@app.get("/docs-list")
def docs():
    return lib.list()


@app.post("/upload")
def upload(file: UploadFile):
    try:
        return lib.add(file.filename, file.file.read(32 * 1024**2 + 1))
    except (ValueError, zipfile.BadZipFile, KeyError) as e:
        raise HTTPException(422, str(e))
    except Exception:
        raise HTTPException(
            422, "Không đọc được tệp. Kiểm tra định dạng, mật khẩu và OCR."
        )


@app.post("/select/{vid}")
def select(vid: str, enabled: bool):
    try:
        lib.activate(vid, enabled)
    except ValueError as e:
        raise HTTPException(404, str(e))
    return lib.list()


class Question(BaseModel):
    query: str = Field(min_length=1, max_length=1200)
    session: str = Field(max_length=70)


@app.post("/ask")
def ask(q: Question):
    try:
        return lib.ask(q.query, q.session)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/history/{session}")
def history(session: str):
    return lib.history(session)


@app.get("/backup")
def backup():
    p = root / (uuid.uuid4().hex + ".sqlite")
    lib.backup(p)
    return FileResponse(
        p, filename="structqa-backup.sqlite", background=BackgroundTask(p.unlink)
    )


@app.get("/source/{vid}")
def source(vid: str):
    from urllib.parse import quote

    from fastapi.responses import Response

    with lib.connect() as db:
        r = db.execute("select name,raw from versions where id=?", (vid,)).fetchone()
    if not r:
        raise HTTPException(404)
    return Response(
        r[1],
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(r[0])},
    )


@app.get("/sessions")
def sessions():
    with lib.connect() as db:
        return [
            dict(session=s, question=q[:72])
            for s, q in db.execute(
                "select session,q from turns where seq in (select min(seq) from turns group by session) order by seq desc"
            )
        ]
