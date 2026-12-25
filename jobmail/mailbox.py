"""读邮件文件：.mbox（Gmail 用 Google Takeout 导出的）和 .eml（单封邮件）。

只读本地文件，不连接任何邮箱，也不需要密码。
"""

from __future__ import annotations

import email
import hashlib
import mailbox
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from email import policy
from email.message import EmailMessage
from email.utils import parsedate_to_datetime
from pathlib import Path

from .text import html_to_text


@dataclass
class Mail:
    message_id: str
    thread: str
    sent_at: str        # 统一成 UTC：2027-01-05T09:30:00Z
    sender: str
    subject: str
    body: str


def _text(value) -> str:
    return " ".join(str(value or "").split())


def _body(msg: EmailMessage) -> str:
    """优先用纯文字，没有的话用网页格式转成文字。附件不读。"""
    for kind in ("plain", "html"):
        part = msg.get_body(preferencelist=(kind,))
        if part is None:
            continue
        try:
            text = part.get_content()
        except (LookupError, UnicodeDecodeError, KeyError):     # 写错的编码名字，比如 charset=gb2312-1980
            raw = part.get_payload(decode=True) or b""
            text = next((raw.decode(c) for c in ("utf-8", "gb18030") if _decodes(raw, c)), raw.decode("latin-1"))
        if kind == "html" or "<html" in text[:500].lower():
            text = html_to_text(text)
        if text.strip():
            return text.strip()
    return ""


def _decodes(raw: bytes, charset: str) -> bool:
    try:
        raw.decode(charset)
        return True
    except UnicodeDecodeError:
        return False


def _when(msg: EmailMessage) -> str:
    try:
        t = parsedate_to_datetime(_text(msg["Date"]))
    except (TypeError, ValueError):
        return ""
    t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(raw: bytes) -> Mail:
    msg = email.message_from_bytes(raw, policy=policy.default)
    sender, subject, body, sent = _text(msg["From"]), _text(msg["Subject"]), _body(msg), _when(msg)
    ids = re.findall(r"<([^<>\s]+)>", _text(msg["Message-ID"]))
    # 没有编号的邮件，用内容算一个，这样重复导入时编号还是一样
    own = ids[0] if ids else hashlib.sha256("\n".join([sender, subject, sent, body]).encode()).hexdigest()[:32]
    before = re.findall(r"<([^<>\s]+)>", _text(msg["References"]) + " " + _text(msg["In-Reply-To"]))
    thread = _text(msg["X-GM-THRID"]) or (before[0] if before else own)
    return Mail(own, thread, sent or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sender, subject, body)


def read(path: Path) -> Iterator[Mail]:
    """读一个 .mbox、一个 .eml，或者一个装着它们的文件夹。"""
    path = Path(path)
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.suffix.lower() in {".eml", ".mbox"}:
                yield from read(p)
    elif path.suffix.lower() == ".eml":
        yield parse(path.read_bytes())
    elif path.suffix.lower() == ".mbox":
        box = mailbox.mbox(str(path), create=False)
        try:
            for key in box.keys():
                yield parse(box.get_bytes(key))
        finally:
            box.close()
    else:
        raise ValueError(f"只支持 .mbox 和 .eml：{path.name}")
