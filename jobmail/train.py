"""训练邮件分类模型，并且决定“多大的把握才能自动处理”。

练习材料有三种：
    1. 569 封专门编写的练习邮件（data/practice），每封做 3 个版本
    2. 1,200 封真实的普通邮件（Enron 公开数据），都当作“其他”，让第一关不乱报
    3. 你自己改过的结果，权重更高
"""

from __future__ import annotations

import csv
import io
import random
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

from .classifier import (MODEL_PATH, EmailClassifier, Linear, TwoGates, email_sentences, sentence_features, summarize,
                         whole_features)
from .labels import LABELS
from .practice import load_practice
from .text import split_sentences

ROOT = Path(__file__).resolve().parent.parent
ENRON = ROOT / "data" / "external" / "enron_spam_data.zip"
ENRON_TRAIN, ENRON_DEV, ENRON_TEST = 1200, 1800, 5000
COPIES = 3
OTHER = LABELS.index("other")
TARGET = 0.97                       # 自动处理的部分，至少要这么准
STRENGTH, MERGE_STRENGTH = 30.0, 3.0
# 每封普通邮件的分量很小：它们数量多，太重的话模型会什么都当成“其他”
REAL_WHOLE, REAL_SENTENCE, REAL_MERGE = 0.1, 0.1, 0.2
REAL_PICK = 10                      # 每封普通邮件最多取几句来练
MINE = 3.0                          # 你改过的邮件，一封顶三封
# 被拒、面试的邮件里也有“感谢您的申请”，单看这句分不清是哪一类，所以不拿来练
UNCLEAR = re.compile(r"thank|appl(y|ied|ication)|interest|感谢|谢谢|投递|申请", re.I)


def load_enron() -> tuple[list[dict], list[dict], list[dict]]:
    """返回（练习用，调试用，考试用）三份真实普通邮件，没有重叠，内容重复的也去掉。"""
    if not ENRON.exists():
        return [], [], []
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    seen, rows = set(), []
    with zipfile.ZipFile(ENRON) as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8", errors="replace")):
            key = " ".join((r["Subject"] + " " + r["Message"]).split())[:300]
            if len(key) < 20 or key in seen:
                continue
            seen.add(key)
            rows.append({"subject": r["Subject"], "body": r["Message"], "label": "other"})
    random.Random(42).shuffle(rows)
    cut = ENRON_TRAIN + ENRON_DEV
    return rows[:ENRON_TRAIN], rows[ENRON_TRAIN:cut], rows[cut : cut + ENRON_TEST]


def pairs(rows: list[dict]) -> list[tuple[str, str]]:
    return [(r["subject"], r["body"]) for r in rows]


class Material:
    """把练习材料先变成数字，后面反复训练时不用重算。"""

    def __init__(self, real: list[dict], encoder=None, copies: int = COPIES):
        practice = load_practice(copies)
        self.copies = copies
        self.y = np.array([LABELS.index(p.label) for p in practice])
        self.group = np.array([p.group for p in practice])
        self.whole = whole_features([(p.subject, p.body) for p in practice], encoder)
        self.units = self._units([(p.subject, p.body) for p in practice], encoder)

        # 每一句的答案：星号句子属于这封邮件的类别，别的句子都算“其他”
        texts, label, group = [], [], []
        for p in practice:
            for part, key in p.sentences:
                if not key and p.label != "other" and UNCLEAR.search(part):
                    continue
                for s in split_sentences(part):
                    if len(s) >= 3:
                        texts.append(s)
                        label.append(LABELS.index(p.label) if key else OTHER)
                        group.append(p.group)
            if p.label == "other":
                texts.append(p.subject)
                label.append(OTHER)
                group.append(p.group)
        self.sx, self.sy, self.sg = sentence_features(texts, encoder), np.array(label), np.array(group)

        self.real_whole = whole_features(pairs(real), encoder)
        self.real_units = self._units(pairs(real), encoder)
        rng = random.Random(0)
        some = [u[rng.sample(range(len(u)), min(REAL_PICK, len(u)))] for u in self.real_units]
        self.real_sx = np.vstack(some) if some else np.zeros((0, self.sx.shape[1]), dtype=np.float32)

    @staticmethod
    def _units(emails, encoder) -> list[np.ndarray]:
        sentences = [email_sentences(s, b) for s, b in emails]
        flat = sentence_features([s for ss in sentences for s in ss], encoder)
        return np.split(flat, np.cumsum([len(ss) for ss in sentences])[:-1]) if sentences else []


def _fit_sentence(m: Material, groups: np.ndarray, extra=None) -> Linear:
    k = np.isin(m.sg, groups)
    x, y = [m.sx[k], m.real_sx], [m.sy[k], np.full(len(m.real_sx), OTHER)]
    w = [np.full(k.sum(), 1.0 / m.copies), np.full(len(m.real_sx), REAL_SENTENCE)]
    if extra is not None:
        x, y, w = x + [extra[0]], y + [extra[1]], w + [np.full(len(extra[1]), MINE)]
    return Linear.fit(np.vstack(x), np.concatenate(y), np.concatenate(w), STRENGTH)


def _folds(groups: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    groups = groups.copy()
    np.random.default_rng(seed).shuffle(groups)
    return [groups[i::k] for i in range(k)]


def fit(m: Material, groups: np.ndarray, mine: list[dict] | None = None, encoder=None) -> EmailClassifier:
    """用这些组的练习邮件训练。

    “合起来”那一步的输入是逐句的分数。如果直接用训练过的句子模型打分，分数会虚高，
    所以分成 4 份，每一份都由没见过它的句子模型打分。
    """
    k = np.isin(m.group, groups)
    summary, real_summary = np.zeros((len(m.y), 20)), np.zeros((len(m.real_units), 20))
    part = np.arange(len(m.real_units)) % 4
    for i, held in enumerate(_folds(groups, 4, seed=1)):
        model = _fit_sentence(m, np.setdiff1d(groups, held))
        for j in np.where(np.isin(m.group, held))[0]:
            summary[j] = summarize(model.probabilities(m.units[j]))
        for j in np.where(part == i)[0]:
            real_summary[j] = summarize(model.probabilities(m.real_units[j]))
    sentence = _fit_sentence(m, groups)

    x, z, y = [m.whole[k], m.real_whole], [summary[k], real_summary], [m.y[k], np.full(len(real_summary), OTHER)]
    n = [np.full(k.sum(), 1.0 / m.copies)]
    w_whole, w_merge = n + [np.full(len(real_summary), REAL_WHOLE)], n + [np.full(len(real_summary), REAL_MERGE)]
    if mine:
        label = np.array([LABELS.index(r["label"]) for r in mine])
        units = Material._units(pairs(mine), encoder)
        # 不知道你改的邮件里哪一句最关键，就取现在的模型认为最像的一句
        best = [u[[int(sentence.probabilities(u)[:, c].argmax())]] if c != OTHER else u for u, c in zip(units, label)]
        sentence = _fit_sentence(m, groups, (np.vstack(best), np.repeat(label, [len(b) for b in best])))
        x, z = x + [whole_features(pairs(mine), encoder)], z + [np.array([summarize(sentence.probabilities(u)) for u in units])]
        y, w_whole, w_merge = y + [label], w_whole + [np.full(len(mine), MINE)], w_merge + [np.full(len(mine), MINE)]
    y = np.concatenate(y)
    whole = TwoGates.fit(np.vstack(x), y, np.concatenate(w_whole), STRENGTH)
    merge = TwoGates.fit(np.vstack(z), y, np.concatenate(w_merge), MERGE_STRENGTH)
    return EmailClassifier(whole, sentence, merge, encoder=encoder)


def cross_validate(m: Material) -> np.ndarray:
    """每封练习邮件都由没见过它的模型来判断。同一封的 3 个版本放在同一组。"""
    groups = np.unique(m.group)
    p = np.zeros((len(m.y), len(LABELS)))
    for held in _folds(groups, 5, seed=0):
        model = fit(m, np.setdiff1d(groups, held))
        rows = np.where(np.isin(m.group, held))[0]
        z = np.array([summarize(model.sentence.probabilities(m.units[j])) for j in rows])
        p[rows] = (model.merge.probabilities(z) + model.whole.probabilities(m.whole[rows])) / 2
    return p


def pick_threshold(p: np.ndarray, truth: np.ndarray, target: float = TARGET) -> float:
    """最低的门槛：把握不低于它的那些，正确率不低于 target。"""
    confidence, right = p.max(axis=1), p.argmax(axis=1) == truth
    order = np.argsort(-confidence)
    rate = np.cumsum(right[order]) / np.arange(1, len(order) + 1)
    good = np.where(rate >= target)[0]
    if len(good) == 0:
        return 1.0
    return float(np.ceil(confidence[order[good[-1]]] * 100) / 100)


def train(mine: list[dict] | None = None, path: Path | None = MODEL_PATH, encoder=None, auto: float | None = None):
    """返回（模型，说明）。mine 是你改过的邮件，每封要有 subject、body、label。

    auto 不给的话，用交叉验证重新定门槛，要多花几分钟。
    """
    real, dev, _ = load_enron()
    m = Material(real, encoder)
    info: dict = {"练习邮件": len(np.unique(m.group)), "真实普通邮件": len(real), "你改过的邮件": len(mine or [])}
    if auto is None:
        p = cross_validate(m)
        right, auto = p.argmax(axis=1) == m.y, pick_threshold(p, m.y)
        kept = p.max(axis=1) >= auto
        info |= {
            "交叉验证：正确率": round(float(right.mean()), 4),
            "门槛": auto,
            "交叉验证：能自动处理的比例": round(float(kept.mean()), 4),
            "交叉验证：自动处理的正确率": round(float(right[kept].mean()), 4),
        }
    model = fit(m, np.unique(m.group), mine, encoder)
    model.auto = auto
    if dev:
        q = model.predict_many(pairs(dev))
        info["调试用的真实普通邮件"] = len(dev)
        info["误报"] = sum(r.label != "other" for r in q)
        info["自动处理里的误报"] = sum(r.label != "other" and r.confidence >= auto for r in q)
    if path:
        model.save(path)
    return model, info
