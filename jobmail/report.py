"""运行 analytics.sql 里的查询。"""

from __future__ import annotations

import re
from pathlib import Path

from .tracker import Tracker


def load_queries() -> dict[str, str]:
    text = (Path(__file__).resolve().parent / "analytics.sql").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^-- name: (\w+)\s*$", text)
    return dict(zip(parts[1::2], (p.strip() for p in parts[2::2])))


def run(tracker: Tracker, name: str) -> list[dict]:
    queries = load_queries()
    if name not in queries:
        raise ValueError(f"没有这个查询：{name}。有：{'、'.join(queries)}")
    return tracker.rows(queries[name])


def everything(tracker: Tracker) -> dict[str, list[dict]]:
    return {name: tracker.rows(sql) for name, sql in load_queries().items()}
