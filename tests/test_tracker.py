import json
import sqlite3

import pytest

from jobmail.tracker import Tracker


def status(t, i=1):
    return t.rows("SELECT status FROM application_status WHERE application_id = ?", i)[0]["status"]


def test_application_without_date_is_todo(tracker):
    tracker.add_application("Harbor Lane", "Data Analyst")
    assert status(tracker) == "todo"


def test_status_is_the_furthest_step_not_the_last_mail(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.import_mails([mail("interview", day="2027-01-05"), mail("applied", day="2027-01-06")])
    assert status(tracker) == "interview"


def test_rejection_ends_it_but_new_progress_reopens_it(tracker):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.add_event(1, "rejection", "2027-01-10", "human")
    assert status(tracker) == "rejection"
    tracker.add_event(1, "interview", "2027-01-20", "human")
    assert status(tracker) == "interview"


def test_offer_stays_offer_until_a_later_rejection(tracker):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.add_event(1, "offer", "2027-01-10", "human")
    tracker.add_event(1, "interview", "2027-01-12", "human")
    assert status(tracker) == "offer"
    tracker.add_event(1, "rejection", "2027-01-15", "human")
    assert status(tracker) == "rejection"


def test_withdrawn_wins_only_when_it_is_last(tracker):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.add_event(1, "withdrawn", "2027-01-10", "human")
    assert status(tracker) == "withdrawn"
    tracker.add_event(1, "interview", "2027-01-11", "human")
    assert status(tracker) == "interview"


def test_same_file_twice_changes_nothing(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    mails = [mail("interview"), mail("rejection", day="2027-01-09")]
    first = tracker.import_mails(mails + mails[:1])
    assert (first["新邮件"], first["重复，跳过"]) == (2, 1)
    before = tracker.rows("SELECT COUNT(*) AS n FROM events")
    assert tracker.import_mails(mails)["新邮件"] == 0
    assert tracker.rows("SELECT COUNT(*) AS n FROM events") == before


def test_undo_keeps_history_and_recomputes_status(tracker):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    e = tracker.add_event(1, "rejection", "2027-01-10", "model")
    tracker.undo(e)
    assert status(tracker) == "applied"
    assert [h["undone"] for h in tracker.history(1)] == [0, 1]
    with pytest.raises(ValueError):
        tracker.undo(e)                     # 不能撤销两次


@pytest.mark.parametrize("sql", ["UPDATE events SET type = 'offer'", "DELETE FROM events"])
def test_events_cannot_be_changed_even_with_sql(tracker, sql):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    with pytest.raises(sqlite3.IntegrityError):
        tracker.db.execute(sql)


def test_low_confidence_goes_to_review_and_changes_nothing(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    assert tracker.import_mails([mail("offer", 0.69)])["等你确认"] == 1
    assert status(tracker) == "applied"
    r = tracker.open_reviews()[0]
    assert (r["label"], r["candidates"]) == ("offer", [1])
    tracker.confirm(r["id"], "offer", application_id=1)
    assert status(tracker) == "offer"
    assert tracker.open_reviews() == []


def test_confidence_exactly_at_the_threshold_is_automatic(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    assert tracker.import_mails([mail("offer", 0.70)])["自动记录"] == 1


def test_unsure_other_is_shown_only_when_it_may_matter(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    sure, known = mail("other", 0.95), mail("other", 0.60)                  # 提到了投过的公司，问一下
    stranger = mail("other", 0.60, company="Quillfeather")                  # 不认识的公司，少打扰
    likely = mail("other", 0.45, company="Quillfeather")                    # 不认识，但是一半以上可能是进展
    out = tracker.import_mails([sure, known, stranger, likely])
    assert (out["和求职进展无关"], out["等你确认"]) == (2, 2)


def test_two_roles_in_one_company_are_told_apart(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.add_application("Harbor Lane", "Data Analyst Intern", "2027-01-01")
    tracker.import_mails([mail("interview", role="Data Analyst Intern")])
    assert (status(tracker, 1), status(tracker, 2)) == ("applied", "interview")


def test_first_half_of_a_rare_name_is_enough(tracker, mail):
    tracker.add_application("Zorvane Technologies", "Data Analyst", "2027-01-01")
    tracker.add_application("Pebble Road Analytics", "Data Analyst", "2027-01-01")
    tracker.add_application("Global Vision Systems", "Data Analyst", "2027-01-01")
    find = tracker.book.find
    assert find("zorvane")[0] == (1, 0.95) and find("pebbleroad")[0] == (2, 0.95)
    assert all(p < 0.95 for _, p in find("global"))                          # 很多公司都叫 Global，不能确定
    tracker.add_application("Zorvane Health", "Data Analyst", "2027-01-01")
    assert all(p < 0.95 for _, p in find("zorvane"))                        # 有两家都对得上，不能确定


def test_two_roles_and_no_role_in_the_mail_asks_a_human(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.add_application("Harbor Lane", "Data Engineer", "2027-01-01")
    tracker.import_mails([mail("rejection", subject="News from Harbor Lane", body="Hello,\nwe chose someone else.")])
    assert sorted(tracker.open_reviews()[0]["candidates"]) == [1, 2]


def test_reply_in_a_known_thread_needs_no_company_name(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    first = mail("interview")
    tracker.import_mails([first])
    tracker.import_mails([mail("offer", subject="Re: hello", body="It's a yes!", sender="Claire <c@gmail.com>",
                               thread=first.message_id, day="2027-01-20")])
    assert status(tracker) == "offer"


def test_new_company_is_added_only_for_applied(tracker, mail):
    tracker.import_mails([mail("applied", company="Quillfeather")])
    assert [a.company for a in tracker.applications()] == ["Quillfeather"]
    tracker.import_mails([mail("offer", company="Lanternfish Games", day="2027-01-06")])
    assert len(tracker.applications()) == 1 and len(tracker.open_reviews()) == 1


def test_new_role_in_a_known_company_becomes_a_new_application(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.import_mails([mail("applied", role="Product Manager")])
    assert [a.role for a in tracker.applications()] == ["Data Analyst", "Product Manager"]


def test_confirmed_spelling_is_remembered(tracker, mail):
    tracker.add_application("Northern Harbor Machine Works", "Data Analyst", "2027-01-01")
    tracker.import_mails([mail("interview", company="NHMW")])
    tracker.confirm(tracker.open_reviews()[0]["id"], "interview", application_id=1)
    tracker.import_mails([mail("offer", company="NHMW", day="2027-01-09")])     # 第二次就认识了
    assert tracker.open_reviews() == [] and status(tracker) == "offer"


def test_a_totally_different_name_is_not_remembered(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.import_mails([mail("interview", company="Zephyrine Health")])
    tracker.confirm(tracker.open_reviews()[0]["id"], "interview", application_id=1)
    assert tracker.book.find("Zephyrine Health") == [] or tracker.book.find("Zephyrine Health")[0][1] < 1


def test_unknown_role_suggests_a_new_application(tracker, mail):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.import_mails([mail("offer", company="Harbor Lane Pte Ltd", role="Machine Learning Engineer"), mail("offer", 0.5)])
    other, same = sorted(tracker.open_reviews(), key=lambda r: r["confidence"], reverse=True)
    assert other["suggest_new"] and other["company_guess"] == "Harbor Lane" and other["role_guess"] == "Machine Learning Engineer"
    assert not same["suggest_new"] and same["candidates"] == [1]


def test_failed_confirm_changes_nothing(tracker, mail):
    tracker.import_mails([mail("offer", 0.5)])
    r = tracker.open_reviews()[0]
    with pytest.raises(ValueError):
        tracker.confirm(r["id"], "offer", application_id=99)
    with pytest.raises(ValueError):
        tracker.confirm(r["id"], "hired")
    assert len(tracker.open_reviews()) == 1
    assert tracker.rows("SELECT * FROM events") == []


def test_confirm_as_new_application(tracker, mail):
    tracker.import_mails([mail("interview", 0.5, company="Quillfeather")])
    i = tracker.confirm(tracker.open_reviews()[0]["id"], "interview", company="Quillfeather", role="Data Analyst")
    assert status(tracker, i) == "interview"
    assert [c["label"] for c in tracker.corrections()] == ["interview"]


def test_table_import_knows_chinese_columns_and_skips_repeats(tracker, tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("公司,岗位,投递日期\nHarbor Lane,Data Analyst,2027-01-01\n博世,数据分析师,\n,没有公司,\n", encoding="utf-8-sig")
    assert tracker.import_table(p) == {"新增": 2, "没有公司名，跳过": 1}
    assert tracker.import_table(p) == {"已经有了，跳过": 2, "没有公司名，跳过": 1}
    assert [status(tracker, 1), status(tracker, 2)] == ["applied", "todo"]


def test_table_without_company_column_explains_itself(tracker, tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="公司"):
        tracker.import_table(p)


def test_export_can_be_imported_again(tracker, tmp_path):
    tracker.add_application("博世 Bosch", "数据分析师", "2027-01-01", channel="内推")
    assert tracker.export_table(tmp_path / "out.csv") == 1
    other = Tracker(tmp_path / "other.db")
    assert other.import_table(tmp_path / "out.csv") == {"新增": 1}
    assert other.applications()[0].company == "博世 Bosch"
    other.close()


def test_everything_is_still_there_after_reopening(tracker, mail, tmp_path):
    tracker.add_application("Harbor Lane", "Data Analyst", "2027-01-01")
    tracker.import_mails([mail("interview")])
    again = Tracker(tmp_path / "jobs.db", tracker.classifier)
    assert status(again) == "interview"
    assert again.book.find("Harbor Lane Pte Ltd")[0][0] == 1
    again.close()


def test_most_likely_progress_is_reviewed_first(tracker, mail):
    tracker.import_mails([mail("other", 0.45, day="2027-01-01"), mail("offer", 0.65, day="2027-01-09")])
    assert [json.loads(json.dumps(r["label"])) for r in tracker.open_reviews()][0] == "offer"
