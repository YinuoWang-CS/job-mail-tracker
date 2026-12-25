"""公司名匹配的考试：用真实上市公司的名字。

数据：FinanceDatabase（MIT 许可）。同一个 ISIN（证券编号）在不同交易所有不同写法，
所以 ISIN 就是标准答案，不需要人工标注。

题目分两种：
    有答案的题：给一种写法，要在名单里找到同一家公司
    没答案的题：这家公司不在名单里，正确做法是回答“没有”

名单也分两种：
    大名单：4 万多家公司，很难，用来做压力测试
    小名单：随机 300 家，像一个人的申请表，和实际使用时一样

运行：python benchmarks/company_benchmark.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from jobmail.company import (  # noqa: E402
    FEATURES,
    NameIndex,
    PairModel,
    WordCounts,
    core_tokens,
    fold,
    pair_features,
    simple_key,
)

DATA = ROOT / "data" / "external" / "equities.parquet"
N_ABSENT = 3000       # 没答案的题有几道
TARGET = 0.99         # 自动匹配要求的正确率（在练习题上定门槛）
SMALL = 300           # 小名单的大小，像一个人的申请表
N_HARD = 4000         # 从练习题那一半公司里，找多少家来当“很像但不是”的例子

# 股票名字后面常有“B 类股、记名股、存托凭证”这类说明，和公司名无关。
# 所有方法都先去掉它们，这样比较才公平。
SECURITY_TAIL = re.compile(
    r"[\s,\-–(]+("
    r"class [a-z0-9]\b|cl\.? ?[a-z]\b|series [a-z0-9]+\b|registered|registe?r?e?|regi|reg\.?\b|reg\.? ?sh|namn|inhaber|"
    r"aandelen|aan\b|aktier|akt\b|actions?\b|act\b|units?\b|ord(inary)?\b|shs?\b|shares?\b|(sp(on(sored)?)?\.? ?)?adr\b|"
    r"sponsored|american dep|depositary|depository|cdr\b|cad hedged|pref(erred)?\b|pfd\b|common stock|voting|non.voting|"
    r"warrants?\b|rights?\b|stock\b|\(?publ\b|cvr\b|r\.?$|u\.un|un\b"
    r").*$",
    re.I,
)


# 判断“有没有共同的词”时不算数的词
TOO_COMMON = {w[:4] for w in "the and inc corp corporation company limited ltd plc group holdings holding".split()}


def drop_security_words(name: str) -> str:
    short = SECURITY_TAIL.sub("", name).strip(" ,-(")
    return short if len(re.sub(r"[^A-Za-z0-9]", "", short)) >= 3 else name


def domain(url) -> str | None:
    if not isinstance(url, str) or not url:
        return None
    host = re.sub(r"^www\d?\.", "", re.sub(r"^https?://", "", url.lower()).split("/")[0])
    return host or None


def half(key: str) -> str:
    """按编号的哈希分成练习题和考试题。同一家公司不会同时出现在两边。"""
    return "dev" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 2 == 0 else "test"


def plain(name: str) -> str:
    """只留字母和数字。用来判断“只差大小写和标点”。"""
    return re.sub(r"\W+", "", fold(name))


def no_shared_word(a: str, b: str) -> bool:
    """两个写法没有任何一个共同的词（只比前 4 个字母）。

    这种题多半是公司改了名，或者数据库把编号标错了。只看名字，谁也做不出来。
    """
    ta = {t[:4] for t in re.findall(r"[a-z0-9]{3,}", fold(a))} - TOO_COMMON
    tb = {t[:4] for t in re.findall(r"[a-z0-9]{3,}", fold(b))} - TOO_COMMON
    return not (ta & tb)


def load():
    d = pd.read_parquet(DATA, columns=["name", "isin", "website"])
    d["name"] = d["name"].astype("string").str.strip()
    d = d[d["name"].notna() & d["isin"].notna() & (d["name"] != "")]
    d["name"] = d["name"].map(drop_security_words)
    names_of: dict[str, Counter] = defaultdict(Counter)
    site_of: dict[str, set] = defaultdict(set)
    for name, isin, web in d.itertuples(index=False):
        names_of[isin][name] += 1
        if (w := domain(web)) is not None:
            site_of[isin].add(w)
    return names_of, site_of


def build(names_of):
    """每家公司选最常见的写法进名单，其他写法当题目。"""
    canonical = {k: min(c, key=lambda n: (-c[n], -len(n), n)) for k, c in names_of.items()}
    owner: dict[str, set] = defaultdict(set)
    for isin, name in canonical.items():
        owner[plain(name)].add(isin)
    questions, skipped = [], Counter()
    for isin, c in names_of.items():
        seen = {plain(canonical[isin])}
        for name in sorted(c):
            key = plain(name)
            if key in seen:                       # 只差大小写和标点，太简单
                continue
            seen.add(key)
            if no_shared_word(name, canonical[isin]):
                skipped["没有共同的词（改名或编号标错）"] += 1
            elif owner.get(key):                  # 正好是名单里另一家公司的名字，答案自相矛盾
                skipped["和另一家公司重名"] += 1
            else:
                questions.append((isin, name))
    single = sorted(k for k, c in names_of.items() if len(c) == 1)
    rng = np.random.default_rng(7)
    absent = [single[i] for i in rng.choice(len(single), N_ABSENT, replace=False)]
    absent_set = set(absent)
    entity: dict[str, list[str]] = defaultdict(list)   # 名单：去掉“没答案的题”那些公司
    for isin, name in canonical.items():
        if isin not in absent_set:
            entity[name].append(isin)
    rest = [k for k in single if k not in absent_set and half(k) == "dev"]
    hard = [rest[i] for i in rng.choice(len(rest), N_HARD, replace=False)]
    return canonical, questions, skipped, absent, hard, entity


class Truth:
    """判断找到的公司对不对。"""

    def __init__(self, canonical, site_of, entity):
        self.canonical, self.site_of, self.entity = canonical, site_of, entity

    def same(self, isin: str, found: str) -> bool:
        # 编号一样、官网一样，或者去掉后缀后名字完全一样，都算同一家
        if isin in self.entity[found]:
            return True
        if core_tokens(self.canonical[isin]) == core_tokens(found):
            return True
        mine = self.site_of.get(isin, set())
        return any(mine & self.site_of.get(other, set()) for other in self.entity[found])


def summary(rows) -> dict:
    """rows: [(有没有答案, 有没有回答, 答对没有)]"""
    present = [r for r in rows if r[0]]
    answered = [r for r in rows if r[1]]
    right = sum(r[2] for r in rows)
    return {
        "答对的比例": round(sum(r[2] for r in present) / len(present), 4),
        "回答里正确的比例": round(right / len(answered), 4) if answered else None,
        "答错几次": len(answered) - right,
        "没答案的题里乱答几次": sum(1 for r in rows if not r[0] and r[1] and not r[2]),
    }


def main() -> None:
    start = time.time()
    names_of, site_of = load()
    canonical, questions, skipped, absent, hard, entity = build(names_of)
    names = sorted(entity)
    truth = Truth(canonical, site_of, entity)
    print(f"名单 {len(names):,} 个名字；有答案的题 {len(questions):,}；没答案的题 {len(absent):,}")

    parts = {"dev": [], "test": []}
    for isin, name in questions:
        parts[half(isin)].append((isin, name, True))
    for isin in absent:
        parts[half(isin)].append((isin, canonical[isin], False))

    words = WordCounts.from_names(names)
    words.save()
    words = WordCounts.load()       # 训练和使用时用同一份词频表
    index = NameIndex(names, words)
    print(f"建索引 {time.time() - start:.1f} 秒")

    # 练习题：找候选、算特征、训练
    found = {}
    t0 = time.time()
    for part, rows in parts.items():
        found[part] = [index.search(name) for _, name, _ in rows]
    per_query = (time.time() - t0) / sum(map(len, parts.values()))
    X, y = [], []
    feats = {}
    for part, rows in parts.items():
        feats[part] = [
            [pair_features(name, c.name, index.word_idf) for c in cands]
            for (_, name, _), cands in zip(rows, found[part])
        ]
    for (isin, _, _), cands, fs in zip(parts["dev"], found["dev"], feats["dev"]):
        for c, f in zip(cands, fs):
            X.append(f)
            y.append(int(truth.same(isin, c.name)))
    # “很像但不是”的例子：每家公司最像的 3 个别的公司，比如 Fund II 和 Fund III
    for isin in hard:
        others = [c for c in index.search(canonical[isin]) if not truth.same(isin, c.name)][:3]
        for c in others:
            X.append(pair_features(canonical[isin], c.name, index.word_idf))
            y.append(0)
    clf = LogisticRegression(max_iter=2000).fit(np.array(X), np.array(y))
    model = PairModel(clf.coef_[0].tolist(), float(clf.intercept_[0]))

    def judge(isin, name, has, cands, fs):  # 用当时的 model 打分
        """取分数最高的候选，看对不对。"""
        if not cands:
            return (has, 0.0, False, name, canonical[isin], "")
        s, i = max((model.score(f), -i) for i, f in enumerate(fs))
        return (has, s, truth.same(isin, cands[-i].name), name, canonical[isin], cands[-i].name)

    dev, test = (
        [judge(*q, c, f) for q, c, f in zip(parts[p], found[p], feats[p])] for p in ("dev", "test")
    )

    def small_lists(part):
        """每次随机抽 300 家当名单：40 家是题目的答案，其余是别的公司。"""
        r = np.random.default_rng(11)
        with_answer = [q for q in parts[part] if q[2]]
        without = [q for q in parts[part] if not q[2]]
        out = []
        for i in range(0, len(with_answer), 40):
            batch = with_answer[i : i + 40]
            chosen = {canonical[isin] for isin, _, _ in batch}
            while len(chosen) < SMALL:
                chosen.add(names[int(r.integers(len(names)))])
            chosen = sorted(chosen)
            small = NameIndex(chosen, words)
            ask = batch + [without[int(k)] for k in r.choice(len(without), 60, replace=False)]
            for isin, name, has in ask:
                cands = small.search(name)
                fs = [pair_features(name, c.name, small.word_idf) for c in cands]
                out.append((*judge(isin, name, has, cands, fs), chosen))
        return out

    dev_small = small_lists("dev")

    def pick_threshold(scored, target):
        """练习题上，正确率能到 target 的最低门槛。"""
        best = 1.01
        for t in sorted({round(s, 3) for _, s, *_ in scored}, reverse=True):
            ans = [r for r in scored if r[1] >= t]
            if ans and sum(r[2] for r in ans) / len(ans) >= target:
                best = t
        return best

    model.auto = pick_threshold(dev, TARGET)

    def pick_review(scored, auto):
        """人工确认的下限：交给人看的里面，至少一半是对的，不浪费人的时间。"""
        best = auto
        for t in sorted({round(s, 3) for _, s, *_ in scored if s < auto}, reverse=True):
            mid = [r for r in scored if t <= r[1] < auto]
            if len(mid) >= 20 and sum(r[2] for r in mid) / len(mid) < 0.5:
                break
            best = t
        return best

    model.review = pick_review(dev, model.auto)
    # 实际使用时名单很小，单独定一套门槛
    big = {"自动": model.auto, "人工确认": model.review}
    dev, test = list(dev), list(test)
    # 名单小，撞名的公司就少，同样的分数更可信。用练习题重新校准，让分数接近真实的把握
    z = np.array([[model.logit_of(r[1])] for r in dev_small])
    cal = LogisticRegression(max_iter=2000).fit(z, np.array([int(r[2]) for r in dev_small]))
    a, b = float(cal.coef_[0][0]), float(cal.intercept_[0])
    model = PairModel([w * a for w in model.weights], model.bias * a + b)
    dev_small, test_small = small_lists("dev"), small_lists("test")
    small_auto = pick_threshold(dev_small, TARGET)
    small_review = pick_review(dev_small, small_auto)
    model.auto, model.review = small_auto, small_review

    # ---------------------------------------------- 对照组
    lower = {n.lower(): n for n in names}
    simple, core = {}, {}
    for n in names:
        simple.setdefault(simple_key(n), n)
        core.setdefault(core_tokens(n), n)

    def run_exact(part, table, key):
        rows = []
        for isin, name, has in parts[part]:
            hit = table.get(key(name))
            rows.append((has, hit is not None, hit is not None and truth.same(isin, hit)))
        return rows

    def run_fuzzy(part):
        q = [name.lower() for _, name, _ in parts[part]]
        choices = [n.lower() for n in names]
        out = []
        for i in range(0, len(q), 400):
            m = process.cdist(q[i : i + 400], choices, scorer=fuzz.token_sort_ratio, workers=-1, dtype=np.uint8)
            for j, k in enumerate(m.argmax(axis=1)):
                isin, name, has = parts[part][i + j]
                out.append((has, float(m[j, k]), truth.same(isin, names[k]), name, canonical[isin], names[k]))
        return out

    t0 = time.time()
    fuzzy_dev, fuzzy_test = run_fuzzy("dev"), run_fuzzy("test")
    fuzzy_t = pick_threshold(fuzzy_dev, TARGET)
    print(f"模糊匹配对照组 {time.time() - t0:.1f} 秒，门槛 {fuzzy_t}")

    def cut(scored, t):
        return [(has, s >= t, s >= t and ok) for has, s, ok, *_ in scored]

    table = {
        "完全一样（只忽略大小写）": summary(run_exact("test", lower, str.lower)),
        "简单规则（去标点、去 Inc 和 Ltd）": summary(run_exact("test", simple, simple_key)),
        "我的清洗规则（多国后缀、重音、缩写）": summary(run_exact("test", core, core_tokens)),
        "模糊匹配（token_sort_ratio）": summary(cut(fuzzy_test, fuzzy_t)),
        "我的方法：自动匹配": summary(cut(test, model.auto)),
    }

    review = [r for r in test if model.review <= r[1] < model.auto]
    present = [r for r in test if r[0]]

    def exact_small(key):
        rows = []
        for has, _, _, name, answer, _, chosen in test_small:
            hit = next((n for n in chosen if key(n) == key(name)), None)
            same = hit is not None and (hit == answer or core_tokens(hit) == core_tokens(answer))
            rows.append((has, hit is not None, same))
        return rows

    s_review = [r for r in test_small if small_review <= r[1] < small_auto]
    s_present = [r for r in test_small if r[0]]
    small_table = {
        "简单规则（去标点、去 Inc 和 Ltd）": summary(exact_small(simple_key)),
        "我的清洗规则（多国后缀、重音、缩写）": summary(exact_small(core_tokens)),
        "我的方法：自动匹配": summary([(r[0], r[1] >= small_auto, r[1] >= small_auto and r[2]) for r in test_small]),
    }
    small_extra = {
        "考试题": {"有答案": len(s_present), "没答案": len(test_small) - len(s_present)},
        "自动答对 + 人工确认能找回的比例": round(
            sum(r[2] and r[1] >= small_review for r in s_present) / len(s_present), 4
        ),
        "要人确认的题": len(s_review),
        "要人确认的题里，第一个候选就对的比例": round(sum(r[2] for r in s_review) / max(len(s_review), 1), 4),
        "门槛": {"自动": small_auto, "人工确认": small_review},
    }
    extra = {
        "考试题": {"有答案": len(present), "没答案": len(test) - len(present)},
        "没有放进考试的写法": dict(skipped),
        "自动答对 + 人工确认能找回的比例": round(sum(r[2] and r[1] >= model.review for r in present) / len(present), 4),
        "要人确认的题": len(review),
        "要人确认的题里，第一个候选就对的比例": round(sum(r[2] for r in review) / max(len(review), 1), 4),
        "门槛": {**big, "模糊匹配": fuzzy_t},
        "找一次要多少毫秒": round(per_query * 1000, 2),
        "名单大小": len(names),
        "训练用的配对": len(y),
        "特征的系数": dict(zip(FEATURES, [round(w, 2) for w in clf.coef_[0]])),
    }
    model.save(trained_on="FinanceDatabase，练习题那一半", names=len(names))
    result = {
        "小名单（300 家，像一个人的申请表）": {"方法比较": small_table, "更多": small_extra},
        "大名单（压力测试）": {"方法比较": table, "更多": extra},
    }
    (ROOT / "results" / "company_benchmark.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    wrong = [r for r in test if r[1] >= big["自动"] and not r[2]]
    missed = [r for r in present if not (r[2] and r[1] >= big["人工确认"])]
    small_wrong = [r[:6] for r in test_small if r[1] >= small_auto and not r[2]]
    rows = (
        [("小名单答错", *r) for r in small_wrong]
        + [("大名单答错", *r) for r in wrong]
        + [("大名单没找到", *r) for r in missed]
    )
    pd.DataFrame(rows, columns=["类型", "有答案", "分数", "对不对", "题目", "正确答案", "我的答案"]).to_csv(
        ROOT / "results" / "company_errors.csv", index=False
    )
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"总用时 {time.time() - start:.0f} 秒")


if __name__ == "__main__":
    main()
