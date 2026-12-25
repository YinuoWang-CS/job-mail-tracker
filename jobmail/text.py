"""文字处理：把一封邮件变成干净的文字、句子和词。"""

from __future__ import annotations

import html
import re
import unicodedata

CJK = r"\u4e00-\u9fff"


def html_to_text(source: str) -> str:
    """把 HTML 邮件变成纯文字。邮件的 HTML 很简单，不需要专门的库。"""
    s = re.sub(r"(?is)<(style|script|head|title).*?</\1\s*>", " ", source)
    s = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h[1-6]|table)>", "\n", s)
    s = re.sub(r"(?s)<!--.*?-->", " ", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    return html.unescape(s)


# 回复邮件里引用的旧内容，从这些行开始都不要。不然会把旧邮件的意思也算进来
QUOTE_START = re.compile(
    r"^\s*(>|-{2,}\s*(original message|forwarded message|原始邮件|转发的邮件)|"
    r"on .{5,80} wrote:|在 ?.{5,60}写道[：:]|发件人[：:]|from:\s.+@)",
    re.I,
)


def clean_body(body: str) -> str:
    """去掉引用、网址、多余的空白。"""
    lines = []
    for line in body.replace("\r", "").replace("\u200b", "").split("\n"):
        if QUOTE_START.match(line) and lines:
            break
        lines.append(line)
    text = unicodedata.normalize("NFKC", "\n".join(lines))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


# clean_body 会把全角的！？；变成半角，所以中文要看标点后面是不是汉字
SENTENCE_END = re.compile(rf"(?<=[.!?])\s+(?=[A-Z\"'(0-9])|(?<=[!?;~])\s*(?=[{CJK}])|(?<=。)|\n+")


def split_sentences(body: str) -> list[str]:
    """正文 → 一句一句。英文看句号加空格加大写，中文看句号，换行也算一句。"""
    return [s.strip() for s in SENTENCE_END.split(clean_body(body)) if s and s.strip()]


def language(text: str) -> str:
    """中文字超过一成，就当作中文邮件。"""
    chinese = len(re.findall(rf"[{CJK}]", text))
    letters = len(re.findall(r"[A-Za-z]", text))
    return "zh" if chinese * 4 > letters and chinese >= 2 else "en"


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\S+@\S+", " ", text)          # 邮箱地址
    text = re.sub(r"\d+", "0", text)               # 数字都换成 0，模型不用记具体日期
    out: list[str] = []
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text)
    out += words
    out += [f"{a} {b}" for a, b in zip(words, words[1:])]
    # 中文没有空格，直接取相邻的 2 个字和 3 个字，不需要分词库
    for run in re.findall(rf"[{CJK}]+", text):
        out += [run[i : i + 2] for i in range(len(run) - 1)]
        out += [run[i : i + 3] for i in range(len(run) - 2)]
    return out


def analyze(doc: tuple[str, str]) -> list[str]:
    """(主题, 正文) → 词。给对照组 TF-IDF 用。主题里的词另加一份，前面标 S:，因为主题更重要。"""
    subject, body = doc
    head = _tokens(subject)
    return head + ["S:" + t for t in head] + _tokens(clean_body(body)[:4000])
