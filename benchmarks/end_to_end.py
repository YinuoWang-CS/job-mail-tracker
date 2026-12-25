"""从头到尾的考试：导入申请表和邮箱，看每个申请最后的状态对不对。

邮箱是 scripts/make_demo.py 编的，做 5 个不同的（随机种子 1 到 5），答案是已知的。
和一个简单的做法比较：关键词规则分类 + 公司名去掉标点和后缀后要完全一样 + 岗位名原样出现在邮件里。

运行：python benchmarks/end_to_end.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from jobmail.company import simple_key  # noqa: E402
from jobmail.mailbox import read  # noqa: E402
from jobmail.rules import classify_by_rules  # noqa: E402
from jobmail.tracker import Tracker  # noqa: E402
from make_demo import make  # noqa: E402

RANK = {"applied": 1, "assessment": 2, "interview": 3, "offer": 4, "rejection": 5}


def true_status(app: dict) -> str:
    """正确答案：按时间顺序，最后走到哪一步。表里写了投递日期的，至少是已投递。"""
    steps = app["steps"] or ["applied"]
    return "rejection" if "rejection" in steps else max(steps, key=RANK.get)


def pair_up(tracker: Tracker, truth: list[dict]) -> dict[int, int]:
    """数据库里的申请 → 答案里的申请。看它收到的邮件大多数属于谁；没有邮件的，看公司和岗位。"""
    owner = {mail: i for i, a in enumerate(truth) for mail in a["emails"]}
    out = {}
    for a in tracker.applications():
        ids = [r["message_id"] for r in tracker.rows(
            "SELECT m.message_id FROM live_events e JOIN emails m ON m.id = e.email_id WHERE e.application_id = ?", a.id)]
        votes = Counter(owner[i] for i in ids if i in owner)
        same = [i for i, t in enumerate(truth) if t["in_table"] and t["company"] == a.company and t["role"] == a.role]
        if same:
            out[a.id] = same[0]
        elif votes:
            out[a.id] = votes.most_common(1)[0][0]
    return out


def score(tracker: Tracker, truth: list[dict]) -> int:
    """最后状态正确的申请有几个。每个申请都要在数据库里有，状态也要对。"""
    pairs = pair_up(tracker, truth)
    status = {a.id: a.status for a in tracker.applications()}
    right = 0
    for i, t in enumerate(truth):
        mine = [k for k, v in pairs.items() if v == i]
        right += len(mine) == 1 and status[mine[0]] == true_status(t)       # 一个申请变成了两条，也算错
    return right


def event_check(tracker: Tracker, truth: list[dict], answers: dict) -> tuple[int, int]:
    """模型自动记录的事件里，类别和申请都对的有几个。"""
    pairs = pair_up(tracker, truth)
    good = total = 0
    for r in tracker.rows("""SELECT e.application_id, e.type, m.message_id FROM live_events e JOIN emails m ON m.id = e.email_id
                             WHERE e.actor = 'model'"""):
        total += 1
        t = pairs.get(r["application_id"])
        good += r["type"] == answers["mails"][r["message_id"]]["label"] and t is not None and r["message_id"] in truth[t]["emails"]
    return good, total


def human(tracker: Tracker, truth: list[dict], answers: dict) -> int:
    """模拟一个不会出错的人，按顺序处理所有待确认。"""
    owner = {mail: i for i, a in enumerate(truth) for mail in a["emails"]}
    n = 0
    for r in tracker.open_reviews():
        mid = tracker.rows("SELECT message_id FROM emails WHERE id = ?", r["email_id"])[0]["message_id"]
        label = answers["mails"][mid]["label"]
        n += 1
        if label == "other":
            tracker.confirm(r["id"], "other")
            continue
        i = owner[mid]
        mine = [k for k, v in pair_up(tracker, truth).items() if v == i]
        if mine:
            tracker.confirm(r["id"], label, application_id=mine[0])
        else:
            tracker.confirm(r["id"], label, company=truth[i]["company"], role=truth[i]["role"])
    return n


def baseline(folder: Path, truth: list[dict]) -> tuple[int, int, int]:
    """简单的做法。返回（状态正确的申请数，自动记录里对的，自动记录的总数）。"""
    table = [t for t in truth if t["in_table"]]
    found: dict[int, list[str]] = {i: ["applied"] for i, t in enumerate(truth) if t["in_table"]}
    owner = {mail: i for i, a in enumerate(truth) for mail in a["emails"]}
    good = total = 0
    seen = set()
    for m in sorted(read(folder / "inbox.mbox"), key=lambda m: m.sent_at):
        if m.message_id in seen:
            continue
        seen.add(m.message_id)
        label = classify_by_rules(m.subject, m.body)
        if label == "other":
            continue
        text = f"{m.sender} {m.subject} {m.body}"
        same = [t for t in table if f" {simple_key(t['company'])} " in f" {simple_key(text)} "]
        same = [t for t in same if t["role"].lower() in text.lower()] or same
        if len(same) != 1:
            continue
        i = truth.index(same[0])
        total += 1
        good += owner.get(m.message_id) == i and truth[i]["steps"][truth[i]["emails"].index(m.message_id)] == label
        found[i].append(label)
    right = sum(1 for i, t in enumerate(truth) if i in found and
                ("rejection" if "rejection" in found[i] else max(found[i], key=RANK.get)) == true_status(t))
    return right, good, total


def main() -> None:
    total: Counter = Counter()
    classifier = None
    for seed in range(1, 6):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            info = make(folder, seed)
            answers = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
            truth = answers["applications"]
            t = Tracker(folder / "jobs.db", classifier)
            t.import_table(folder / "applications.csv")
            first = t.import_mails(read(folder / "inbox.mbox"))
            again = t.import_mails(read(folder / "inbox.mbox"))
            classifier = t.classifier
            total["申请"] += len(truth)
            total["求职进展的邮件"] += info["求职进展"]
            total["无关的邮件"] += info["邮件"] - info["求职进展"]
            total["重复的邮件，跳过"] += first["重复，跳过"]
            total["同一个文件再导入一次，新增的记录"] += again["新邮件"]
            good, n = event_check(t, truth, answers)
            total["自动记录"] += n
            total["自动记录里正确的"] += good
            total["只靠自动，状态正确的申请"] += score(t, truth)
            total["请人确认的邮件"] += human(t, truth, answers)
            total["人确认以后，状态正确的申请"] += score(t, truth)
            total["被当成无关的求职邮件"] += t.rows("SELECT COUNT(*) AS n FROM emails WHERE decision = 'ignored' AND message_id IN (%s)" % ",".join(
                "'" + m + "'" for m, a in answers["mails"].items() if a["label"] != "other"))[0]["n"]
            right, good, n = baseline(folder, truth)
            total["简单做法：状态正确的申请"] += right
            total["简单做法：自动记录"] += n
            total["简单做法：自动记录里正确的"] += good
            t.close()
    out = dict(total)
    (ROOT / "results" / "end_to_end.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
