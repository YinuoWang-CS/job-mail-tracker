"""练习材料和考卷不能重复，不然考试分数是假的。"""

import json
import re
from pathlib import Path

from jobmail.labels import LABELS
from jobmail.practice import load_practice

ROOT = Path(__file__).resolve().parent.parent
POLITE = re.compile(r"(?i)thank|congrat|dear |hi |hello|regards|sincerely|appreciate|interest in|look forward|equal opportunity|application|team|recruit|"
                    r"感谢|谢谢|您好|你好|祝|顺利")


def sentences(text):
    """有内容的句子。客套话和“会议时间：”这种很短的不算，它们在哪里都一样。"""
    out = set()
    for part in re.split(r"(?<=[.!?。！？])\s*|\n+", text):
        short = re.sub(r"\W|\d", "", part).lower()
        if not POLITE.search(part) and len(short) >= (8 if re.search(r"[\u4e00-\u9fff]", short) else 16):
            out.add(short)
    return out


def test_every_class_is_practised_in_both_languages():
    seen = {(p.lang, p.label) for p in load_practice(1)}
    assert seen == {(lang, k) for lang in ("en", "zh") for k in LABELS}


def test_all_blanks_are_filled():
    assert not any("{" in p.subject + p.body or "*" in p.subject + p.body for p in load_practice(3))


def test_copies_share_a_group_and_the_first_copy_is_unchanged():
    rows = load_practice(3)
    assert all(rows[i].group == rows[i + 1].group == rows[i + 2].group for i in range(0, len(rows), 3))
    assert len(rows[0].sentences) < len(rows[1].sentences)


def test_exam_sentences_are_not_in_the_practice_material():
    practice = set().union(*(sentences(p.subject + "\n" + p.body) for p in load_practice(1)))
    for name in ("test_emails.jsonl", "external_emails.jsonl"):
        with open(ROOT / "benchmarks" / "data" / name, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                assert not practice & sentences(r["body"]), r["id"]


def test_demo_messages_are_not_in_the_practice_material():
    practice = set().union(*(sentences(p.subject + "\n" + p.body) for p in load_practice(1)))
    for lang in ("en", "zh"):
        text = (ROOT / "data" / "demo" / f"messages.{lang}.txt").read_text(encoding="utf-8").replace(" | ", "\n")
        assert not practice & sentences(text)
