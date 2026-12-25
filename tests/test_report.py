from jobmail import report


def fill(t):
    """5 个申请：1 个没有消息，1 个直接被拒，1 个测评后被拒，1 个面试中，1 个录用。"""
    steps = [[], [("rejection", 11)], [("assessment", 5), ("rejection", 9)], [("interview", 21)], [("interview", 7), ("offer", 15)]]
    for i, s in enumerate(steps, 1):
        t.add_application(f"Company {'ABCDE'[i - 1]}", "Data Analyst", "2027-01-01", channel="官网" if i <= 3 else "内推")
        for kind, day in s:
            t.add_event(i, kind, f"2027-01-{day:02d}", "human")


def test_funnel_counts_past_steps_not_only_the_current_status(tracker):
    fill(tracker)
    assert {r["stage"]: r["n"] for r in report.run(tracker, "funnel")} == {"已投递": 5, "有回应": 4, "测评或面试": 3, "面试": 2, "录用": 1}


def test_waiting_uses_the_first_reply_and_the_median(tracker):
    fill(tracker)
    rows = {r["type"]: r for r in report.run(tracker, "waiting")}
    assert (rows["rejection"]["n"], rows["rejection"]["median_days"]) == (1, 10.0)
    assert (rows["interview"]["n"], rows["interview"]["median_days"]) == (2, 13.0)      # (20 + 6) / 2
    assert (rows["assessment"]["n"], rows["assessment"]["median_days"]) == (1, 4.0)


def test_channels(tracker):
    fill(tracker)
    assert {r["channel"]: (r["n"], r["moved_on"]) for r in report.run(tracker, "channels")} == {"官网": (3, 1), "内推": (2, 2)}


def test_undone_events_do_not_count(tracker):
    fill(tracker)
    offer = [h["id"] for h in tracker.history(5) if h["type"] == "offer"][0]
    tracker.undo(offer)
    assert {r["stage"]: r["n"] for r in report.run(tracker, "funnel")}["录用"] == 0


def test_reports_work_on_an_empty_database(tracker):
    out = report.everything(tracker)
    assert out["funnel"][0]["n"] == 0 and out["quiet"] == []


def test_todo_is_not_part_of_the_funnel(tracker):
    tracker.add_application("Harbor Lane", "Data Analyst")
    assert report.run(tracker, "funnel")[0]["n"] == 0
