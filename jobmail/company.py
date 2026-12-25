"""公司名匹配。

同一家公司有很多写法：
    Bosch / Robert Bosch (M) Sdn Bhd / 博世
    AstraZeneca / AstraZeneca 阿斯利康 / 阿斯利康（中国）有限公司

做法分三步：
    1. clean_tokens   把名字拆成词，去掉“有限公司、Inc、Sdn Bhd”这类后缀
    2. NameIndex      用“越少见的词越重要”的办法，快速找出最像的几个候选
    3. pair_features  给每个候选算特征，交给逻辑回归打分（0 到 1）
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
from rapidfuzz.distance import JaroWinkler

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_PATH = Path(__file__).resolve().parent / "company_model.json"
WORD_COUNT_PATH = Path(__file__).resolve().parent / "word_counts.json"

# 各国公司的法律后缀。它们只说明公司类型，不能用来区分公司。
LEGAL_WORDS = set(
    """
    inc incorporated corp corporation co company ltd limited llc llp lp plc
    ag gmbh kg kgaa se ev eg mbh
    sa sas sarl sasu sca scs spa srl sapa nv bv cv cva vof
    ab as asa aps oy oyj hf ehf publ
    kk pte pty sdn bhd berhad tbk pt jsc pjsc ojsc ooo oao zao
    sab sapi sacv ltda eireli sl slu sau
    zrt nyrt kft doo dd ad ead sp zoo
    aktiengesellschaft aktiebolag societas europaea aktieselskab
    societe anonyme sociedad anonima public pcl publicly
    """.split()
)
# 有些国家把后缀写在最前面，比如 PT Bank Central Asia、AB Volvo
LEGAL_PREFIX = {"pt", "ab", "oy", "ooo", "oao", "zao", "jsc", "pjsc", "cong", "ty"}

# 常见的缩写，换回完整的词
ABBREVIATIONS = {
    "intl": "international", "int": "international", "grp": "group", "gp": "group",
    "hldg": "holdings", "hldgs": "holdings", "holding": "holdings", "hlds": "holdings",
    "tech": "technology", "technologies": "technology", "techs": "technology",
    "svcs": "services", "svc": "services", "service": "services", "sys": "systems", "system": "systems",
    "mgmt": "management", "mgt": "management", "mfg": "manufacturing", "ind": "industries", "inds": "industries",
    "industry": "industries", "pharma": "pharmaceuticals", "pharm": "pharmaceuticals",
    "pharmaceutical": "pharmaceuticals", "res": "resources", "resource": "resources",
    "invt": "investment", "inv": "investment", "investments": "investment", "fin": "financial",
    "finl": "financial", "natl": "national", "univ": "university", "dev": "development",
    "eng": "engineering", "engr": "engineering", "elec": "electric", "bancorporation": "bancorp",
    "ltdr": "ltd", "solution": "solutions", "enterprise": "enterprises",
}

# 国家和地区。子公司的名字里常常带着它们。
PLACE_WORDS = set(
    """
    china chinese malaysia singapore india japan korea taiwan hongkong hong kong
    asia apac pacific europe emea usa us uk america americas american
    germany france italy spain sweden norway denmark finland netherlands ireland
    m s beijing shanghai shenzhen guangzhou suzhou kuala lumpur penang
    """.split()
)

ZH_LEGAL = re.compile(
    r"(股份有限公司|有限责任公司|有限公司|股份公司|集团公司|总公司|分公司|子公司|公司|集团|控股|研发中心)$"
)
ZH_PLACE = re.compile(
    r"^(中国|大中华区|亚太|北京|上海|深圳|广州|苏州|杭州|南京|成都|武汉|西安|天津|重庆|香港|台湾|马来西亚|新加坡)"
)
CJK = r"\u4e00-\u9fff"

# NFKD 拆不开的字母，手动换
SPECIAL_LETTERS = str.maketrans(
    {"ø": "o", "ł": "l", "ß": "ss", "æ": "ae", "œ": "oe", "đ": "d", "ð": "d", "þ": "th", "ı": "i"}
)


def fold(text: str) -> str:
    """统一写法：全角变半角、大写变小写、去掉重音符号。"""
    text = unicodedata.normalize("NFKC", text).lower().translate(SPECIAL_LETTERS)
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def split_scripts(name: str) -> tuple[str, str]:
    """把中英混写的名字拆成两半：('AstraZeneca', '阿斯利康')。"""
    text = unicodedata.normalize("NFKC", name)
    chinese = "".join(re.findall(rf"[{CJK}()]+", text))
    chinese = re.sub(r"\(\)", "", chinese)
    latin = re.sub(rf"[{CJK}]+", " ", text)
    latin = re.sub(r"\(\s*\)", " ", latin)
    return latin.strip(), chinese.strip("()")


@lru_cache(maxsize=300_000)
def clean_tokens(name: str) -> tuple[str, ...]:
    """英文名 → 词的元组。缩写点会合起来：S.A. → sa，N.V. → nv。"""
    text = fold(name).replace("&", " and ").replace("'", "").replace("’", "")
    # 连续的单个字母加点，合成一个词
    text = re.sub(r"\b(?:[a-z]\.\s?){2,}(?:[a-z]\b)?", lambda m: " " + re.sub(r"[.\s]", "", m.group()) + " ", text)
    # 印度和新加坡的 Private Limited 是一个整体，等于 Ltd。单独的 private 可能是名字的一部分，不能删
    text = re.sub(r"\b(?:private|pvt)\s+(?=limited|ltd)", " ", text)
    tokens = re.findall(r"[a-z0-9]+", text)
    return tuple(tokens)


@lru_cache(maxsize=300_000)
def core_tokens(name: str) -> tuple[str, ...]:
    """去掉法律后缀后剩下的词。

    第一个词不删：NV Energy、AS Roma、SAS 的开头看起来像后缀，其实是名字。
    """
    tokens = [ABBREVIATIONS.get(t, t) for t in clean_tokens(name)]
    if len(tokens) > 1 and tokens[0] in LEGAL_PREFIX | {"the"}:
        tokens = tokens[1:]
    core = tokens[:1] + [t for t in tokens[1:] if t not in LEGAL_WORDS]
    return tuple(core)


def clean_chinese(name: str) -> str:
    """中文名 → 最短的核心：阿斯利康（中国）有限公司 → 阿斯利康。"""
    text = re.sub(r"\([^)]*\)", "", unicodedata.normalize("NFKC", name))
    text = "".join(re.findall(rf"[{CJK}]+", text))
    while True:
        shorter = ZH_LEGAL.sub("", text)
        if shorter == text or len(shorter) < 2:
            break
        text = shorter
    shorter = ZH_PLACE.sub("", text)
    return shorter if len(shorter) >= 2 else text


def simple_key(name: str) -> str:
    """对照组：常见的简单做法。小写、去标点、去英文后缀，然后要求完全一样。"""
    text = re.sub(r"[^\w\s]", "", name.lower())
    text = re.sub(r"\b(inc|llc|corp|co|ltd|limited|group|holdings)\b", "", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- 找候选


def _grams(tokens: tuple[str, ...]) -> Counter:
    """词 + 每个词的三字母片段。片段能认出拼错和被截断的词。"""
    out: Counter = Counter()
    for token in tokens:
        out["w:" + token] += 1
        padded = f"^{token}$"
        for i in range(len(padded) - 2):
            out["g:" + padded[i : i + 3]] += 1
    return out


@dataclass
class Candidate:
    index: int
    name: str
    cosine: float
    score: float = 0.0


class WordCounts:
    """一个词在多少家公司的名字里出现过。越少见，越能说明是哪家公司。

    自己的申请表只有几百家公司，数不准，所以用 4 万多家上市公司的名字来数。
    """

    def __init__(self, n: int, df: dict[str, int], floor: int = 1):
        self.n, self.df, self.floor = n, df, floor

    def idf(self, token: str) -> float:
        return log((1 + self.n) / (1 + self.df.get(token, self.floor - 1))) + 1

    @classmethod
    def from_names(cls, names) -> "WordCounts":
        df: Counter = Counter()
        for name in names:
            df.update(set(core_tokens(name)))
        return cls(len(names), df)

    def save(self, path: Path = WORD_COUNT_PATH, at_least: int = 4) -> None:
        """只存出现 4 次以上的词，文件小很多；没存的按“不到 4 次”算。"""
        kept = {k: v for k, v in sorted(self.df.items()) if v >= at_least}
        path.write_text(
            json.dumps({"n": self.n, "floor": at_least, "df": kept}, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path = WORD_COUNT_PATH) -> "WordCounts":
        body = json.loads(path.read_text(encoding="utf-8"))
        return cls(body["n"], body["df"], body["floor"])


class NameIndex:
    """倒排索引：给一个名字，快速找出最像的几个。"""

    def __init__(self, names: list[str], words: WordCounts | None = None):
        self.names = list(names)
        self.words = words or WordCounts.from_names(self.names)
        self.n = max(len(self.names), 1)
        grams = [_grams(core_tokens(n)) for n in self.names]
        self.df: Counter = Counter()
        for g in grams:
            self.df.update(g.keys())
        rows: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, g in enumerate(grams):
            weights = {k: self._weight(k, c) for k, c in g.items()}
            norm = sqrt(sum(w * w for w in weights.values())) or 1.0
            for k, w in weights.items():
                rows[k].append((i, w / norm))
        # 每个片段对应两列数字：第几个名字、权重
        self.postings = {
            k: (np.array([i for i, _ in v], dtype=np.int32), np.array([w for _, w in v], dtype=np.float32))
            for k, v in rows.items()
        }

    def idf(self, key: str) -> float:
        """越少见的词，数字越大。没见过的词按最少见算。"""
        return log((1 + self.n) / (1 + self.df.get(key, 0))) + 1

    def word_idf(self, token: str) -> float:
        return self.words.idf(token)

    def _weight(self, key: str, count: int) -> float:
        # 整个词比三字母片段更可信，给 2 倍
        return (2.0 if key.startswith("w:") else 1.0) * self.idf(key) * (1 + log(count))

    def search(self, name: str, top: int = 8, max_postings: int = 6000) -> list[Candidate]:
        g = _grams(core_tokens(name))
        if not g or not self.names:
            return []
        weights = {k: self._weight(k, c) for k, c in g.items()}
        norm = sqrt(sum(w * w for w in weights.values())) or 1.0
        scores = np.zeros(self.n, dtype=np.float32)
        hit = False
        # 先看少见的片段；太常见的跳过，它们几乎不影响结果，却最费时间
        for k in sorted(weights, key=lambda k: self.df.get(k, 0)):
            if k not in self.postings:
                continue
            ids, values = self.postings[k]
            if len(ids) > max_postings and hit:
                continue
            scores[ids] += values * (weights[k] / norm)
            hit = True
        if not hit:
            return []
        k = min(top, self.n)
        best = np.argpartition(-scores, k - 1)[:k]
        best = sorted((i for i in best.tolist() if scores[i] > 0), key=lambda i: (-scores[i], i))
        return [Candidate(i, self.names[i], float(scores[i])) for i in best]


# ---------------------------------------------------------------- 打分

FEATURES = [
    "same_core",        # 去掉后缀后完全一样
    "covered_a",        # 甲的词有多少能在乙里找到（按重要程度加权）
    "covered_b",        # 反过来
    "first_word",       # 第一个词一样不一样
    "missing_rare_a",   # 甲里最重要的、在乙里找不到的词有多重要
    "missing_rare_b",
    "whole_jw",         # 整个名字的相似度
    "cut_off",          # 一个是另一个的开头，比如显示不下被截断
    "same_words",       # 词都一样，只是顺序不同
    "number_conflict",  # 数字对不上，比如 Fund II 和 Fund III
    "shared_words",     # 一样的词有几个（取对数）
]

ROMAN = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"}


def _token_match(a: str, b: str) -> float:
    """两个词有多像。支持截断：inter 和 international。"""
    if a == b:
        return 1.0
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) >= 3 and long_.startswith(short):
        return 0.92
    if len(short) >= 4:
        s = JaroWinkler.similarity(a, b)
        if s >= 0.92:
            return s * 0.95
    return 0.0


def _coverage(a: tuple[str, ...], b: tuple[str, ...], idf) -> tuple[float, float]:
    """返回（a 被 b 盖住的比例，没盖住的词里最大的重要程度）。"""
    total = covered = 0.0
    worst = 0.0
    for t in a:
        w = idf(t)
        best = max((_token_match(t, u) for u in b), default=0.0)
        total += w
        covered += w * best
        worst = max(worst, w * (1 - best))
    return (covered / total if total else 0.0), worst


def is_acronym(a: str, b: str) -> bool:
    """LSEG 和 London Stock Exchange Group：一个是另一个的首字母。

    只当作线索，不自动匹配：两家不同的公司可能有同样的缩写。
    """
    short, long_ = sorted((clean_tokens(a), clean_tokens(b)), key=len)
    if len(short) != 1 or len(long_) < 2 or not 2 <= len(short[0]) <= 6:
        return False
    words = [t for t in long_ if t not in {"of", "the", "and", "de", "for"}]
    initials = "".join(w[0] for w in words)
    no_legal = "".join(w[0] for w in words if w not in LEGAL_WORDS)
    return short[0] in (initials, no_legal)


def pair_features(a: str, b: str, idf) -> list[float]:
    ta, tb = core_tokens(a), core_tokens(b)
    cov_a, miss_a = _coverage(ta, tb, idf)
    cov_b, miss_b = _coverage(tb, ta, idf)
    ja, jb = "".join(ta), "".join(tb)
    short, long_ = sorted((ja, jb), key=len)
    num_a = {t for t in ta if t.isdigit() or t in ROMAN}
    num_b = {t for t in tb if t.isdigit() or t in ROMAN}
    return [
        float(ja == jb),
        cov_a,
        cov_b,
        _token_match(ta[0], tb[0]) if ta and tb else 0.0,
        min(miss_a / 12, 1.0),
        min(miss_b / 12, 1.0),
        JaroWinkler.similarity(" ".join(ta), " ".join(tb)),
        float(ja != jb and len(short) >= 10 and long_.startswith(short)),
        float(ja != jb and set(ta) == set(tb)),
        float(num_a != num_b),
        log(1 + len(set(ta) & set(tb))),
    ]


class PairModel:
    """逻辑回归。训练好的系数存在 JSON 里，用的时候不需要 scikit-learn。"""

    def __init__(self, weights: list[float], bias: float, auto: float = 0.9, review: float = 0.4):
        self.weights, self.bias = list(weights), float(bias)
        self.auto, self.review = float(auto), float(review)

    def score(self, features: list[float]) -> float:
        z = self.bias + sum(w * x for w, x in zip(self.weights, features))
        return 1 / (1 + exp(-max(min(z, 60), -60)))

    @staticmethod
    def logit_of(p: float) -> float:
        """把 0 到 1 的分数还原成逻辑回归里的原始分。"""
        p = min(max(p, 1e-12), 1 - 1e-12)
        return log(p / (1 - p))

    def save(self, path: Path = MODEL_PATH, **info) -> None:
        body = {
            "features": FEATURES,
            "weights": [round(w, 6) for w in self.weights],
            "bias": round(self.bias, 6),
            "auto": self.auto,
            "review": self.review,
            **info,
        }
        path.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "PairModel":
        body = json.loads(path.read_text(encoding="utf-8"))
        if body["features"] != FEATURES:
            raise ValueError("模型文件和代码里的特征不一致，请重新训练")
        return cls(body["weights"], body["bias"], body["auto"], body["review"])


def best_match(index: NameIndex, model: PairModel, name: str, top: int = 8) -> list[Candidate]:
    """找候选 → 打分 → 从高到低排好。"""
    found = index.search(name, top=top)
    for c in found:
        c.score = model.score(pair_features(name, c.name, index.word_idf))
    found.sort(key=lambda c: (-c.score, -c.cosine, c.index))
    return found


def load_aliases(path: Path | None = None) -> list[tuple[str, str, list[str]]]:
    """读中英文对照表：[(英文名, 中文名, [其他叫法])]。"""
    path = path or DATA_DIR / "company_aliases.csv"
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            others = [x.strip() for x in (row.get("others") or "").split("|") if x.strip()]
            out.append((row["en"].strip(), row["zh"].strip(), others))
    return out
