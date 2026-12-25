"""测试用的工具。大部分测试用假的分类模型，不需要下载 118 MB 的句子向量模型。"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "benchmarks")]

from jobmail.classifier import Prediction  # noqa: E402
from jobmail.labels import LABELS  # noqa: E402
from jobmail.mailbox import Mail  # noqa: E402
from jobmail.tracker import Tracker  # noqa: E402


class FakeClassifier:
    """主题写成“interview 0.95 | 真正的主题”，它就照着回答。没写就是其他。"""

    auto = 0.7

    def predict_many(self, emails):
        out = []
        for subject, body in emails:
            label, p = "other", 0.99
            words = subject.split(" | ")[0].split()
            if len(words) == 2 and words[0] in LABELS:
                label, p = words[0], float(words[1])
            rest = (1 - p) / (len(LABELS) - 1)
            out.append(Prediction(label, p, {k: p if k == label else rest for k in LABELS}, "en", body.split("\n")[0]))
        return out


@pytest.fixture
def tracker(tmp_path):
    t = Tracker(tmp_path / "jobs.db", FakeClassifier())
    yield t
    t.close()


_count = 0


@pytest.fixture
def mail():
    def make(label="other", p=0.95, company="Harbor Lane", role="Data Analyst", day="2027-01-05", thread="", **more):
        global _count
        _count += 1
        own = more.get("message_id", f"m{_count}@example.com")
        subject = more.get("subject", f"Your application for {role} at {company}")
        return Mail(own, thread or own, f"{day}T09:00:00Z", more.get("sender", f"{company} Careers <no-reply@greenhouse.io>"),
                    f"{label} {p} | {subject}", more.get("body", f"Hello,\nthis is about the {role} position at {company}."))

    return make
