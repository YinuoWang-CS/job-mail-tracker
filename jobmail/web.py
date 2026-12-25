"""小网页：待确认、看板、漏斗。只在自己的电脑上打开，不联网。"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import report
from .labels import LABELS, ZH
from .mailbox import read
from .tracker import Tracker

PAGE = Path(__file__).resolve().parent / "static" / "index.html"
MAX_UPLOAD = 300 * 1024 * 1024


class Decision(BaseModel):
    label: str
    application_id: int | None = None
    company: str = ""
    role: str = ""


def create_app(db: str | Path, classifier=None) -> FastAPI:
    app = FastAPI(title="求职邮件助手")
    # 只接受从 localhost 打开的请求。不然别的网站可以改掉域名指向，读到你的邮件（DNS rebinding）
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    tracker = Tracker(db, classifier)
    # SQLite 的一个连接不能同时给几个线程用。这是一个人用的小工具，排队就好
    lock = threading.Lock()

    @app.exception_handler(ValueError)
    def bad_request(_: Request, error: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/")
    def page() -> FileResponse:
        # 邮件内容不可信：网页只运行自己的脚本，不加载任何外面的东西
        return FileResponse(PAGE, headers={"Content-Security-Policy": "default-src 'self' 'unsafe-inline'; img-src 'self' data:"})

    @app.get("/api/labels")
    def labels() -> list[dict]:
        return [{"id": k, "name": ZH[k]} for k in LABELS]

    @app.get("/api/board")
    def board() -> list[dict]:
        with lock:
            return tracker.board()

    @app.get("/api/history/{application_id}")
    def history(application_id: int) -> list[dict]:
        with lock:
            return tracker.history(application_id)

    @app.get("/api/reviews")
    def reviews() -> list[dict]:
        with lock:
            names = {a.id: {"id": a.id, "company": a.company, "role": a.role, "status": a.status} for a in tracker.applications()}
            out = tracker.open_reviews()
        for r in out:
            r["candidates"] = [names[i] for i in r["candidates"]]
        return out

    @app.post("/api/reviews/{review_id}")
    def confirm(review_id: int, d: Decision) -> dict:
        with lock:
            return {"application_id": tracker.confirm(review_id, d.label, d.application_id, d.company.strip(), d.role.strip())}

    @app.post("/api/undo/{event_id}")
    def undo(event_id: int) -> dict:
        with lock:
            tracker.undo(event_id)
        return {"ok": True}

    @app.get("/api/report")
    def full_report() -> dict:
        with lock:
            return report.everything(tracker)

    @app.post("/api/import")
    async def upload(request: Request, name: str) -> dict:
        """上传 .csv（申请表）或 .mbox、.eml（邮件）。文件内容直接放在请求正文里。"""
        kind = Path(name).suffix.lower()
        if kind not in {".csv", ".mbox", ".eml"}:
            raise HTTPException(400, "只支持 .csv、.mbox 和 .eml")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "文件太大（最多 300 MB）。请在 Gmail 里只导出求职标签的邮件")
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(_import, bytes(data), kind)

    def _import(data: bytes, kind: str) -> dict:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"upload{kind}"
            path.write_bytes(data)
            with lock:
                return tracker.import_table(path) if kind == ".csv" else tracker.import_mails(read(path))

    return app
