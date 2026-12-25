"""分类模型的测试。需要先下载句子向量模型：python scripts/get_model.py"""

import numpy as np
import pytest

from jobmail.classifier import EmailClassifier, Linear, TwoGates, email_sentences, summarize
from jobmail.encoder import MODEL
from jobmail.labels import LABELS
from jobmail.train import pick_threshold

needs_model = pytest.mark.skipif(not MODEL.exists(), reason="还没有下载句子向量模型")


@pytest.fixture(scope="module")
def model():
    return EmailClassifier.load()


@needs_model
@pytest.mark.parametrize("subject, body, label", [
    ("Your application", "Thank you for applying.\nUnfortunately, we will not be moving forward with your application.", "rejection"),
    ("Interview", "We would like to invite you to an interview next Tuesday at 10am.", "interview"),
    ("Offer", "We are pleased to offer you the position. Please sign the attached contract.", "offer"),
    ("Test", "Please complete the online coding test within five days.", "assessment"),
    ("We got your application", "Thank you for applying. We have received your application and will review it.", "applied"),
    ("Your order", "Your parcel has been shipped and arrives on Friday.", "other"),
    ("面试邀请", "您好，想邀请您下周二来参加面试。", "interview"),
    ("应聘结果", "很遗憾，您没有通过这次的筛选。", "rejection"),
    ("录用通知", "恭喜您被我们录用，请在周五前签署合同。", "offer"),
    ("笔试通知", "请在三天内完成在线笔试。", "assessment"),
])
def test_clear_mails(model, subject, body, label):
    assert model.predict(subject, body).label == label


@needs_model
def test_reason_is_the_sentence_that_matters(model):
    body = "Hi Mina,\nIt was great to meet you last week.\nWe have decided to continue with other candidates.\nWe wish you all the best."
    assert model.predict("Update", body).reason == "We have decided to continue with other candidates."


@needs_model
def test_long_polite_text_does_not_hide_the_answer(model):
    polite = "\n".join(["Thank you for your interest in our company.", "We are proud of our friendly offices around the world.",
                        "Follow us on LinkedIn to read stories from our colleagues.", "Our mission is to make travel simple."] * 3)
    body = polite + "\nUnfortunately, we have decided not to move forward with your application.\n" + polite
    assert model.predict("Your application", body).label == "rejection"


@needs_model
def test_probabilities_add_up_to_one_and_empty_mail_does_not_crash(model):
    for subject, body in [("", ""), ("Hi", ""), ("", "你好"), ("x" * 5000, "y " * 9000)]:
        p = model.predict(subject, body)
        assert abs(sum(p.probabilities.values()) - 1) < 1e-5


@needs_model
def test_saved_model_gives_the_same_answers(model, tmp_path):
    model.save(tmp_path / "m.npz")
    again = EmailClassifier.load(tmp_path / "m.npz")
    a, b = model.predict("Offer", "We want to hire you."), again.predict("Offer", "We want to hire you.")
    assert a == b and again.auto == model.auto


def test_two_gates_learn_a_simple_rule():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(6), 30)
    x = np.eye(6)[y] + rng.normal(0, 0.05, (180, 6))
    p = TwoGates.fit(x, y, np.ones(180), 30.0).probabilities(x)
    assert (p.argmax(axis=1) == y).all() and np.allclose(p.sum(axis=1), 1)


def test_missing_class_is_reported():
    with pytest.raises(ValueError):
        TwoGates.fit(np.eye(3), np.array([0, 1, 5]), np.ones(3), 1.0)


def test_linear_matches_scikit_learn():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(200, 5)), rng.integers(0, 3, 200)
    for target in (y, y == 1):
        ours = Linear.fit(x, target, np.ones(200), 2.0).probabilities(x)
        theirs = LogisticRegression(alpha=0.5, max_iter=5000).fit(x, target).predict_proba(x)
        assert np.allclose(ours, theirs, atol=1e-4)


def test_summary_of_sentence_scores():
    p = np.array([[0.1, 0.2, 0, 0, 0.1, 0.6], [0.8, 0, 0, 0, 0, 0.2], [0.3, 0, 0, 0, 0.5, 0.2]])
    s = summarize(p)
    assert s[:5].tolist() == [0.8, 0.2, 0, 0, 0.5]          # 每一类的最高分
    assert s[5:10].tolist() == [0.3, 0, 0, 0, 0.1]          # 第二高分
    assert s[10:15].tolist() == [0.1, 0.2, 0, 0, 0.1]       # 第一句（主题）
    assert len(summarize(p[:1])) == 20                      # 只有一句也可以


def test_threshold_is_the_lowest_one_that_is_still_accurate():
    confidence = np.array([0.95, 0.9, 0.8, 0.7, 0.6])
    p = np.zeros((5, len(LABELS)))
    p[:, 0] = confidence
    truth = np.array([0, 0, 0, 1, 0])                       # 第 4 个错了
    assert pick_threshold(p, truth, target=1.0) == 0.8
    assert pick_threshold(p, truth, target=0.8) == 0.6
    assert pick_threshold(p, np.ones(5, dtype=int), target=0.9) == 1.0     # 全错，就全部交给人


def test_subject_is_the_first_sentence():
    assert email_sentences("Hello", "One day. Two days.") == ["Hello", "One day.", "Two days."]
    assert email_sentences("", "") == ["-"]
