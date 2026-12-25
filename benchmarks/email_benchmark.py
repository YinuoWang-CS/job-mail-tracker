"""邮件分类的考试。四份考卷都没有参加训练，也没有用来调参数：

    A 144 封编写的考试邮件：中英文各 72 封，6 个类别一样多。故意写得口语化，不用常见套话
    B 54 封真实拒信：一位求职者 2017 到 2018 年公开的，来自 IBM、Uber、Nike 等公司
    C 5,000 封真实的普通邮件（Enron）：看会不会乱报
    D 130 封别人写的测试邮件：来自 9 个开源的求职邮件工具（都是 MIT 许可）

A 和练习邮件是同一个作者写的，风格可能相近，所以 B、C、D 的结果更可信。

运行：python benchmarks/email_benchmark.py          用仓库里训练好的模型
      python benchmarks/email_benchmark.py --train  先重新训练（大约 8 分钟）
"""

from __future__ import annotations

import base64
import csv
import json
import quopri
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from jobmail.classifier import EmailClassifier, Linear, whole_features  # noqa: E402
from jobmail.labels import LABELS, ZH  # noqa: E402
from jobmail.practice import load_practice  # noqa: E402
from jobmail.rules import classify_by_rules  # noqa: E402
from jobmail.text import analyze, clean_body, html_to_text, language  # noqa: E402
from jobmail.train import COPIES, REAL_WHOLE, load_enron, pairs, train  # noqa: E402

EXAMS = ROOT / "benchmarks" / "data"
REJECTIONS = ROOT / "data" / "external" / "my_rejections.csv"
RESULTS = ROOT / "results"
OTHER = LABELS.index("other")


def load_jsonl(name: str) -> list[dict]:
    with open(EXAMS / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_real_rejections() -> list[dict]:
    """读真实拒信。原文件里有编码残留和 HTML，先还原成普通文字，再去掉重复的。"""
    if not REJECTIONS.exists():
        return []
    rows, seen = [], set()
    with open(REJECTIONS, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            text = r["Text"] or ""
            packed = re.sub(r"\s", "", text)
            if len(packed) > 100 and re.fullmatch(r"[A-Za-z0-9+/]+=*", packed):     # 正文还是 base64 编码
                text = base64.b64decode(packed + "=" * (-len(packed) % 4)).decode("utf-8", "replace")
            elif re.search(r"=\r?\n|=[0-9A-F]{2}", text):
                text = quopri.decodestring(text.encode("utf-8", "replace")).decode("utf-8", "replace")
            text = clean_body(html_to_text(text))
            if len(text) < 80 or text.startswith("[<email.message"):
                continue
            key = re.sub(r"\W+", "", text.lower())[:200]
            if key in seen:
                continue
            seen.add(key)
            # 原作者把一封“已收到申请”也放进了拒信里，这里改正
            label = "applied" if "is currently being reviewed by the hiring team" in " ".join(text.split()) else "rejection"
            rows.append({"subject": " ".join((r["Subject"] or "").split()), "body": text, "label": label})
    return rows


def wilson(k: int, n: int) -> list[float]:
    """比例的 95% 范围。样本少的时候，比“加减两倍标准差”可靠。"""
    if n == 0:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(mid - half), 3), round(float(mid + half), 3)]


def macro_f1(truth: np.ndarray, guess: np.ndarray) -> tuple[float, dict]:
    per = {}
    for i, k in enumerate(LABELS):
        tp = int(((truth == i) & (guess == i)).sum())
        p, r = tp / max(int((guess == i).sum()), 1), tp / max(int((truth == i).sum()), 1)
        per[ZH[k]] = round(2 * p * r / (p + r), 3) if tp else 0.0
    return round(float(np.mean(list(per.values()))), 3), per


def correct(rows: list[dict], guess: np.ndarray) -> np.ndarray:
    """D 里有几封两种答案都说得通（比如“AI 面试”算测评也算面试），accept 里列出了可以接受的答案。"""
    return np.array([LABELS[g] in r.get("accept", [r["label"]]) for r, g in zip(rows, guess)])


def train_tfidf():
    """对照组：同样的练习材料，不用句子向量，只看出现了哪些词。"""
    from sklearn.feature_extraction.text import TfidfVectorizer

    practice, real = load_practice(COPIES), load_enron()[0]
    docs = [(p.subject, p.body) for p in practice] + pairs(real)
    y = np.array([LABELS.index(p.label) for p in practice] + [OTHER] * len(real))
    w = np.r_[np.full(len(practice), 1 / COPIES), np.full(len(real), REAL_WHOLE)]
    vec = TfidfVectorizer(analyzer=analyze, min_df=2, sublinear_tf=True)
    model = Linear.fit(vec.fit_transform(docs), y, w, 10.0)
    return lambda rows: model.probabilities(vec.transform(pairs(rows)))


def main() -> None:
    if "--train" in sys.argv:
        model, info = train()
        (RESULTS / "email_training.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", "utf-8")
    model = EmailClassifier.load()
    exams = {
        "A 编写的考试邮件": load_jsonl("test_emails.jsonl"),
        "B 真实拒信": load_real_rejections(),
        "C 真实普通邮件": load_enron()[2],
        "D 别人写的测试邮件": load_jsonl("external_emails.jsonl"),
    }
    tfidf = train_tfidf()
    scores: dict[str, dict[str, np.ndarray]] = {}
    reasons: dict[str, list[str]] = {}
    seconds = {}
    for name, rows in exams.items():
        start = time.perf_counter()
        guess = model.predict_many(pairs(rows))
        seconds[name] = time.perf_counter() - start
        reasons[name] = [g.reason for g in guess]
        both = np.array([[g.probabilities[k] for k in LABELS] for g in guess])
        whole = np.vstack([model.whole.probabilities(whole_features(pairs(rows[i : i + 200])))
                           for i in range(0, len(rows), 200)])
        rules = np.zeros((len(rows), len(LABELS)))
        rules[np.arange(len(rows)), [LABELS.index(classify_by_rules(r["subject"], r["body"])) for r in rows]] = 1
        scores[name] = {
            "只用关键词规则": rules,
            "TF-IDF + 逻辑回归": tfidf(rows),
            "句子向量：只看整封": whole,
            "句子向量：只看逐句": 2 * both - whole,
            "句子向量：两种取平均（最终版）": both,
        }

    if not all(exams.values()):
        raise SystemExit("缺少外部数据。请先运行：python scripts/get_data.py")
    a, b, c, d = exams
    table = {}
    for method in scores[a]:
        g = {k: s[method].argmax(axis=1) for k, s in scores.items()}
        ok = {k: correct(exams[k], g[k]) for k in exams}
        f1, per = macro_f1(np.array([LABELS.index(r["label"]) for r in exams[a]]), g[a])
        lang = lambda k, x: round(float(ok[k][[language(r["subject"] + r["body"]) == x for r in exams[k]]].mean()), 3)
        table[method] = {
            "A 正确率": round(float(ok[a].mean()), 3), "A 95% 范围": wilson(int(ok[a].sum()), len(ok[a])),
            "A 宏平均 F1": f1, "A 各类 F1": per, "A 英文 / 中文": [lang(a, "en"), lang(a, "zh")],
            "B 认出的拒信": f"{int(ok[b].sum())}/{len(ok[b])}",
            "C 误报": f"{int((~ok[c]).sum())}/{len(ok[c])}",
            "D 正确率": round(float(ok[d].mean()), 3), "D 95% 范围": wilson(int(ok[d].sum()), len(ok[d])),
            "D 英文 / 中文": [lang(d, "en"), lang(d, "zh")],
        }

    # 最终版加上门槛：把握不够的交给人，看自动处理的部分有多准
    final = "句子向量：两种取平均（最终版）"
    detail = {}
    for k, rows in exams.items():
        p = scores[k][final]
        kept, ok = p.max(axis=1) >= model.auto, correct(rows, p.argmax(axis=1))
        detail[k] = {
            "自动处理": f"{int(kept.sum())}/{len(rows)}", "其中正确": f"{int(ok[kept].sum())}/{int(kept.sum())}",
            "正确率 95% 范围": wilson(int(ok[kept].sum()), int(kept.sum())),
            "交给人确认": int((~kept).sum()), "交给人的里面，模型的第一个建议就对": int(ok[~kept].sum()),
        }
    # 第一次考完以后，只看过 B 里单数那一半的结果；双数那一半没有看过
    unseen = correct(exams[b], scores[b][final].argmax(axis=1))[1::2]
    detail[b]["其中没有看过结果的一半"] = f"{int(unseen.sum())}/{len(unseen)}"
    out = {
        "考卷": {k: len(v) for k, v in exams.items()}, "方法比较": table, f"最终版，门槛 {model.auto}": detail,
        "分类一封短邮件（A）要多少毫秒": round(seconds[a] / len(exams[a]) * 1000, 1),
        "分类一封普通邮件（C）要多少毫秒": round(seconds[c] / max(len(exams[c]), 1) * 1000, 1),
        "权重文件大小 KB": round((ROOT / "jobmail" / "email_model.npz").stat().st_size / 1000),
    }
    for k in (a, d):
        g = scores[k][final].argmax(axis=1)
        pair = Counter((r["label"], LABELS[x]) for r, x in zip(exams[k], g))
        out[f"{k[0]} 的结果（行是正确答案）"] = {
            ZH[t]: {ZH[x]: pair[(t, x)] for x in LABELS if pair[(t, x)]} for t in LABELS
        }
    (RESULTS / "email_benchmark.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", "utf-8")
    with open(RESULTS / "email_errors.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["考卷", "编号", "正确答案", "模型的答案", "把握", "自动处理", "模型看重的一句"])
        for k in (a, d):
            p = scores[k][final]
            for r, row, ok, why in zip(exams[k], p, correct(exams[k], p.argmax(axis=1)), reasons[k]):
                if not ok:
                    w.writerow([k[0], r["id"], ZH[r["label"]], ZH[LABELS[row.argmax()]], round(float(row.max()), 2),
                                "是" if row.max() >= model.auto else "否", why])
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
