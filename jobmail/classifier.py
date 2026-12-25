"""邮件分类。两种看法各算一次，再取平均：

    看整封  整封邮件的句子向量 + 主题的向量 + 关键词规则
    看逐句  每一句单独打分，再看最像的那两句。客套话和页脚再多，也不会把关键句冲淡

两种看法都分两关：
    第一关  这封邮件是不是求职进展？（不是 → 其他）
    第二关  是哪一种进展？已投递、测评、面试、录用、被拒
第一关要看很多普通邮件，才不会乱报。第二关不看普通邮件，才不会被它们带偏。

训练用 scikit-learn。训练好的权重存成 .npz（纯数字），使用时只做矩阵乘法。
不用 pickle：换 scikit-learn 版本不会坏，打开别人的模型文件也不会执行代码。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .encoder import SIZE, default_encoder
from .labels import LABELS, STAGES
from .rules import rule_scores
from .text import clean_body, language, split_sentences

MODEL_PATH = Path(__file__).resolve().parent / "email_model.npz"
SUBJECT_WEIGHT, RULE_WEIGHT = 0.3, 0.3
WHOLE = SIZE * 2 + len(LABELS)          # 看整封：774 个数字
SENTENCE = SIZE + len(LABELS)           # 看一句：390 个数字
SUMMARY = len(STAGES) * 4               # 把逐句的分数合起来：20 个数字
MAX_SENTENCES = 40


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    lang: str
    reason: str = ""        # 模型最看重的一句话


# ---------------------------------------------------------------- 把邮件变成数字


def _rules(subject: str, body: str) -> list[float]:
    return [RULE_WEIGHT * min(v, 6.0) / 6.0 for v in rule_scores(subject, body).values()]


def whole_features(emails: list[tuple[str, str]], encoder=None) -> np.ndarray:
    """(主题, 正文) → 整封邮件 384 个数字、主题 384 个、关键词规则 6 个。"""
    if not emails:
        return np.zeros((0, WHOLE), dtype=np.float32)
    encode = encoder or default_encoder()
    subjects = [" ".join(s.split()) for s, _ in emails]
    bodies = [" ".join(clean_body(b).split()) for _, b in emails]
    whole = encode([f"{s}. {b}"[:2000] if s else b[:2000] for s, b in zip(subjects, bodies)])
    heads = encode([s or "-" for s in subjects])
    heads[[i for i, s in enumerate(subjects) if not s]] = 0
    rules = np.array([_rules(s, b) for s, b in zip(subjects, bodies)])
    return np.hstack([whole, SUBJECT_WEIGHT * heads, rules]).astype(np.float32)


def sentence_features(sentences: list[str], encoder=None) -> np.ndarray:
    """一句话 → 384 个数字，加关键词规则 6 个。"""
    if not sentences:
        return np.zeros((0, SENTENCE), dtype=np.float32)
    encode = encoder or default_encoder()
    unique = list(dict.fromkeys(sentences))
    x = np.hstack([encode(unique), np.array([_rules("", s) for s in unique])]).astype(np.float32)
    place = {s: i for i, s in enumerate(unique)}
    return x[[place[s] for s in sentences]]


def email_sentences(subject: str, body: str) -> list[str]:
    """主题算第一句，后面是正文的每一句。"""
    head = [" ".join(subject.split())] if subject.strip() else []
    return (head + [s for s in split_sentences(body) if len(s) >= 3][:MAX_SENTENCES]) or ["-"]


def summarize(p: np.ndarray) -> np.ndarray:
    """每一句的分数（句子数 × 6）→ 20 个数字：最高分、第二高分、第一句的分、总分。"""
    p = p[:, : len(STAGES)]
    top = np.sort(p, axis=0)[::-1]
    second = top[1] if len(top) > 1 else np.zeros(len(STAGES))
    return np.concatenate([top[0], second, p[0], np.log1p(p.sum(axis=0))])


# ---------------------------------------------------------------- 模型


def _softmax(s: np.ndarray) -> np.ndarray:
    s = np.exp(s - s.max(axis=1, keepdims=True))
    return s / s.sum(axis=1, keepdims=True)


class Linear:
    """逻辑回归的权重。fit 用 scikit-learn，probabilities 只用 numpy。"""

    def __init__(self, coef, bias):
        self.coef, self.bias = np.asarray(coef, dtype=np.float32), np.asarray(bias, dtype=np.float32)

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        return _softmax(x @ self.coef.T + self.bias)

    @classmethod
    def fit(cls, x, y, weight, strength: float) -> "Linear":
        """strength 越大，越相信练习材料；越小，权重越保守。"""
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(alpha=1.0 / strength, max_iter=5000).fit(x, y, sample_weight=weight)
        coef, bias = model.coef_, model.intercept_
        if len(coef) == 1:      # 只有两类时，scikit-learn 只存一行，补成两行
            coef, bias = np.vstack([np.zeros_like(coef), coef]), np.concatenate([[0.0], bias])
        return cls(coef, bias)


class TwoGates:
    """先问“是不是求职进展”，再问“是哪一种”。"""

    def __init__(self, gate: Linear, stage: Linear):
        self.gate, self.stage = gate, stage

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        is_job = self.gate.probabilities(x)[:, 1:2]
        return np.hstack([is_job * self.stage.probabilities(x), 1.0 - is_job])

    @classmethod
    def fit(cls, x, y, weight, strength: float) -> "TwoGates":
        job = y < len(STAGES)
        if set(y[job]) != set(range(len(STAGES))):
            raise ValueError("练习邮件里五种求职进展都要有")
        return cls(Linear.fit(x, job, weight, strength), Linear.fit(x[job], y[job], weight[job], strength))


class EmailClassifier:
    PARTS = ("whole.gate", "whole.stage", "sentence", "merge.gate", "merge.stage")

    def __init__(self, whole: TwoGates, sentence: Linear, merge: TwoGates, auto: float = 0.7, encoder=None):
        self.whole, self.sentence, self.merge = whole, sentence, merge
        self.auto = float(auto)                     # 把握不低于它，才自动处理
        self.encoder = encoder

    # ------------------------------------------------------------ 使用

    def probabilities(self, emails: list[tuple[str, str]]) -> tuple[np.ndarray, list[tuple[list[str], np.ndarray]]]:
        """返回（每封邮件 6 个概率，每封邮件的句子和分数）。"""
        sentences = [email_sentences(s, b) for s, b in emails]
        flat = self.sentence.probabilities(sentence_features([s for ss in sentences for s in ss], self.encoder))
        cuts = np.cumsum([len(ss) for ss in sentences])[:-1]
        scored = np.split(flat, cuts)
        by_sentence = self.merge.probabilities(np.array([summarize(p) for p in scored]))
        by_whole = self.whole.probabilities(whole_features(emails, self.encoder))
        return (by_sentence + by_whole) / 2, list(zip(sentences, scored))

    def predict_many(self, emails: list[tuple[str, str]], batch: int = 200) -> list[Prediction]:
        out: list[Prediction] = []
        for start in range(0, len(emails), batch):
            part = emails[start : start + batch]
            p, detail = self.probabilities(part)
            for (subject, body), row, (sentences, scores) in zip(part, p, detail):
                i = int(row.argmax())
                # 最像的一句。结论是“其他”时，找最像求职进展的一句，方便人检查有没有漏掉
                k = i if LABELS[i] != "other" else int(row[: len(STAGES)].argmax())
                reason = re.sub(r"\s+", " ", sentences[int(scores[:, k].argmax())])[:200]
                out.append(Prediction(LABELS[i], float(row[i]), {k: float(v) for k, v in zip(LABELS, row)},
                                      language(subject + " " + body), reason))
        return out

    def predict(self, subject: str, body: str) -> Prediction:
        return self.predict_many([(subject, body)])[0]

    # ------------------------------------------------------------ 存取

    def _parts(self) -> list[Linear]:
        return [self.whole.gate, self.whole.stage, self.sentence, self.merge.gate, self.merge.stage]

    def save(self, path: Path = MODEL_PATH) -> None:
        info = {"labels": LABELS, "auto": self.auto, "sizes": [WHOLE, SENTENCE, SUMMARY]}
        arrays = {}
        for name, part in zip(self.PARTS, self._parts()):
            arrays[name + ".coef"], arrays[name + ".bias"] = part.coef, part.bias
        np.savez_compressed(path, info=np.frombuffer(json.dumps(info).encode("utf-8"), dtype=np.uint8), **arrays)

    @classmethod
    def load(cls, path: Path = MODEL_PATH, encoder=None) -> "EmailClassifier":
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(z["info"].tobytes().decode("utf-8"))
            if info["labels"] != LABELS or info["sizes"] != [WHOLE, SENTENCE, SUMMARY]:
                raise ValueError("模型文件和代码不一致，请重新训练：python -m jobmail train")
            p = {name: Linear(z[name + ".coef"], z[name + ".bias"]) for name in cls.PARTS}
        return cls(TwoGates(p["whole.gate"], p["whole.stage"]), p["sentence"],
                   TwoGates(p["merge.gate"], p["merge.stage"]), info["auto"], encoder)
