"""从邮件里找公司名和岗位名的考试。标准答案都是人工标的：

    A 编写的考试邮件里，6 类中属于求职进展的那些
    B 真实拒信 54 封（标准答案不公开，因为是别人的求职记录）
    D 别人写的测试邮件里，属于求职进展的那些（只标了公司名）

运行：python benchmarks/extract_benchmark.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from email_benchmark import load_jsonl, load_real_rejections, wilson  # noqa: E402
from jobmail.company import CJK, PairModel, WordCounts, clean_chinese, core_tokens, pair_features  # noqa: E402
from jobmail.extract import find_company, find_role  # noqa: E402
from jobmail.role import role_similarity  # noqa: E402

LABELS_B = ROOT / "data" / "external" / "my_rejections_labels.json"
WORDS, MODEL = WordCounts.load(), PairModel.load()


def same_company(a: str, b: str) -> bool:
    if re.search(f"[{CJK}]", a + b):
        return clean_chinese(a) == clean_chinese(b) != ""
    if "".join(core_tokens(a)) == "".join(core_tokens(b)):
        return True
    return MODEL.score(pair_features(a, b, WORDS.idf)) >= MODEL.auto


def check(rows: list[dict], show: bool) -> dict:
    n = {"公司：邮件里有": 0, "公司：找到": 0, "公司：找对": 0, "公司：前三个里有": 0, "公司：邮件里没有": 0, "公司：没有却报了": 0,
         "岗位：邮件里有": 0, "岗位：找到": 0, "岗位：找对": 0}
    for i, r in enumerate(rows, 1):
        found = find_company(r.get("sender", ""), r["subject"], r["body"])
        top = found[0].text if found else ""
        if r.get("company"):
            ok = bool(top) and same_company(top, r["company"])
            n["公司：邮件里有"] += 1
            n["公司：找到"] += bool(top)
            n["公司：找对"] += ok
            n["公司：前三个里有"] += any(same_company(f.text, r["company"]) for f in found[:3])
            if show and not ok:
                print("公司", i, "| 正确", r["company"], "| 找到", [(f.text, f.score) for f in found[:3]], "|", r["subject"][:70])
        else:
            n["公司：邮件里没有"] += 1
            n["公司：没有却报了"] += bool(top)
        if r.get("role"):
            roles = find_role(r["subject"], r["body"], top if found and found[0].score >= 2 else "")
            best = roles[0].text if roles else ""
            ok = bool(best) and role_similarity(best, r["role"]) >= 0.8
            n["岗位：邮件里有"] += 1
            n["岗位：找到"] += bool(best)
            n["岗位：找对"] += ok
            if show and not ok:
                print("岗位", i, "| 正确", r["role"], "| 找到", [(f.text, f.score) for f in roles[:3]], "|", r["subject"][:70])
    n["公司：找对的 95% 范围"] = wilson(n["公司：找对"], n["公司：邮件里有"])
    if n["岗位：邮件里有"]:
        n["岗位：找对的 95% 范围"] = wilson(n["岗位：找对"], n["岗位：邮件里有"])
    return n


def main() -> None:
    show = "--show" in sys.argv
    a = [r for r in load_jsonl("test_emails.jsonl") if r["label"] != "other"]
    # 考试邮件的答案里，有些公司或岗位在邮件里根本没有出现，这种不算
    for r in a:
        text = (r["sender"] + r["subject"] + r["body"]).lower().replace(" ", "")
        r["company"] = r["company"] if r["company"].lower().replace(" ", "") in text else ""
        r["role"] = r["role"] if r["role"].lower().replace(" ", "") in text else ""
    d = [r for r in load_jsonl("external_emails.jsonl") if r["label"] != "other"]
    exams = {"A 编写的考试邮件": a, "D 别人写的测试邮件": d}
    b = load_real_rejections()
    if b and LABELS_B.exists():
        exams["B 真实拒信"] = [{**r, **x} for r, x in zip(b, json.loads(LABELS_B.read_text(encoding="utf-8")))]
    out = {}
    for name, rows in exams.items():
        if show:
            print("==", name)
        out[name] = check(rows, show)
    (ROOT / "results" / "extract_benchmark.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
