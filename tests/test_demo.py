import json

from jobmail.mailbox import read
from make_demo import make


def test_demo_is_the_same_every_time_and_matches_its_answers(tmp_path):
    info = make(tmp_path / "a", seed=3)
    assert make(tmp_path / "b", seed=3) == info
    assert (tmp_path / "a" / "answers.json").read_text("utf-8") == (tmp_path / "b" / "answers.json").read_text("utf-8")
    answers = json.loads((tmp_path / "a" / "answers.json").read_text("utf-8"))
    mails = list(read(tmp_path / "a" / "inbox.mbox"))
    assert len(mails) == info["邮件"] + info["重复的邮件"]
    assert {m.message_id for m in mails} == set(answers["mails"])
    for a in answers["applications"]:
        assert [answers["mails"][m]["label"] for m in a["emails"]] == a["steps"]
