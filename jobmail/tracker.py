"""把所有部分连起来：读邮件 → 分类 → 找公司和岗位 → 对应到申请 → 记一件事。

把握够就自动记录，把握不够就放进“待确认”，让人来决定。人的决定会存下来，以后可以拿来重新训练。
"""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .classifier import EmailClassifier
from .extract import find_company, find_role
from .labels import LABELS, STAGES
from .linker import ROLE_MISMATCH, Application, CompanyBook, link
from .mailbox import Mail

SCHEMA = (Path(__file__).resolve().parent / "schema.sql").read_text(encoding="utf-8")
# 模型说“其他”、但是不确定的时候，求职进展的可能性有多大，才拿去问人。
# 邮件里有你投过的公司，就问得勤一点，免得漏掉；没有，就少打扰
MAYBE_KNOWN, MAYBE_UNKNOWN = 0.25, 0.5


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Tracker:
    def __init__(self, path: str | Path, classifier: EmailClassifier | None = None):
        self.db = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._classifier = classifier
        self.book = CompanyBook()
        for r in self.db.execute("SELECT name, company_id FROM company_names ORDER BY rowid"):
            self.book.add(r["company_id"], r["name"])

    @property
    def classifier(self) -> EmailClassifier:
        if self._classifier is None:
            self._classifier = EmailClassifier.load()
        return self._classifier

    def close(self) -> None:
        self.db.close()

    @contextmanager
    def transaction(self):
        """要么全部成功，要么什么都不变。"""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def rows(self, sql: str, *args) -> list[dict]:
        return [dict(r) for r in self.db.execute(sql, args)]

    # ------------------------------------------------------------ 公司和申请

    def company(self, name: str) -> int:
        """找到这家公司的编号，没有就新建。只认写法完全对得上的，不猜。"""
        name = " ".join(name.split())
        if not name:
            raise ValueError("公司名不能是空的")
        found = self.book.find(name)
        if found and found[0][1] == 1.0:
            return found[0][0]
        old = self.db.execute("SELECT id FROM companies WHERE name = ?", (name,)).fetchone()
        if old:
            return old["id"]
        cur = self.db.execute("INSERT INTO companies (name, created_at) VALUES (?, ?)", (name, now()))
        self._remember(cur.lastrowid, name, "table")
        return cur.lastrowid

    def _remember(self, company_id: int, name: str, source: str) -> None:
        cur = self.db.execute("INSERT OR IGNORE INTO company_names VALUES (?, ?, ?)", (name, company_id, source))
        if cur.rowcount:
            self.book.add(company_id, name)

    def add_application(self, company: str, role: str = "", applied_at: str = "", actor: str = "human", **more) -> int:
        """新建一个申请。给了日期，就同时记一条“已投递”。"""
        cur = self.db.execute(
            "INSERT INTO applications (company_id, role, channel, url, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (self.company(company), role.strip(), more.get("channel", ""), more.get("url", ""), more.get("note", ""), now()),
        )
        if applied_at:
            self.add_event(cur.lastrowid, "applied", applied_at, actor)
        return cur.lastrowid

    def applications(self) -> list[Application]:
        return [Application(**r) for r in self.rows(
            """SELECT a.id, a.company_id, c.name AS company, a.role, s.status
               FROM applications a JOIN companies c ON c.id = a.company_id
               JOIN application_status s ON s.application_id = a.id ORDER BY a.id""")]

    # ------------------------------------------------------------ 事件

    def add_event(self, application_id: int, kind: str, happened_at: str, actor: str, email_id: int | None = None) -> int | None:
        """记一件事。同一封邮件的同一件事只会记一次；已经记过就返回 None。"""
        cur = self.db.execute(
            """INSERT OR IGNORE INTO events (application_id, type, happened_at, recorded_at, actor, email_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (application_id, kind, happened_at, now(), actor, email_id),
        )
        return cur.lastrowid if cur.rowcount else None

    def undo(self, event_id: int) -> None:
        """撤销一件事。原来的记录还在，只是不再算数。"""
        e = self.db.execute("SELECT * FROM live_events WHERE id = ?", (event_id,)).fetchone()
        if e is None:
            raise ValueError(f"没有这条记录，或者已经撤销过了：{event_id}")
        self.db.execute(
            """INSERT INTO events (application_id, type, happened_at, recorded_at, actor, undoes)
               VALUES (?, 'undo', ?, ?, 'human', ?)""", (e["application_id"], now(), now(), event_id))

    # ------------------------------------------------------------ 邮件

    def import_mails(self, mails: Iterable[Mail]) -> dict:
        """导入一批邮件，返回统计。重复的会跳过，所以同一个文件可以放心地导入很多次。"""
        seen = {r["message_id"] for r in self.db.execute("SELECT message_id FROM emails")}
        fresh, repeated = [], 0
        for m in mails:
            if m.message_id in seen:
                repeated += 1
                continue
            seen.add(m.message_id)
            fresh.append(m)
        fresh.sort(key=lambda m: (m.sent_at, m.message_id))         # 按时间顺序处理
        count: Counter = Counter()
        for start in range(0, len(fresh), 100):
            part = fresh[start : start + 100]
            for mail, guess in zip(part, self.classifier.predict_many([(m.subject, m.body) for m in part])):
                with self.transaction():
                    count[self._handle(mail, guess)] += 1
        return {"新邮件": len(fresh), "重复，跳过": repeated, "自动记录": count["auto"], "等你确认": count["review"],
                "和求职进展无关": count["ignored"]}

    def _handle(self, mail: Mail, guess) -> str:
        label, sure = guess.label, guess.confidence >= self.classifier.auto
        companies = find_company(mail.sender, mail.subject, mail.body)
        roles = find_role(mail.subject, mail.body, companies[0].text if companies and companies[0].score >= 2 else "")

        decision, why, best = "ignored", "", []
        if label == "other":
            known = self.book.mentioned(f"{mail.sender} {mail.subject} {mail.body}") or any(
                p == 1.0 for f in companies[:1] for _, p in self.book.find(f.text)[:1])
            if not sure and 1 - guess.probabilities["other"] >= (MAYBE_KNOWN if known else MAYBE_UNKNOWN):
                decision, why = "review", "不确定是不是求职进展"
                label = max(STAGES, key=lambda k: guess.probabilities[k])
        else:
            decision, why = ("auto", "") if sure else ("review", "不确定是哪一种进展")

        target = None
        if decision != "ignored":
            same = self.db.execute(
                """SELECT DISTINCT e.application_id AS id FROM live_events e JOIN emails m ON m.id = e.email_id
                   WHERE m.thread = ? AND m.thread <> ''""", (mail.thread,)).fetchall()
            target = link(label, companies, roles, f"{mail.sender} {mail.subject} {mail.body}", self.book,
                          self.applications(), same[0]["id"] if len(same) == 1 else None)
            best = [target.application_id] if target.application_id else target.candidates
            if target.kind == "unsure":
                decision, why = "review", "；".join(w for w in (why, target.why) if w)

        cur = self.db.execute(
            """INSERT INTO emails (message_id, thread, sent_at, sender, subject, body, label, confidence, job, reason,
                                   company_guess, role_guess, decision, final_label)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (mail.message_id, mail.thread, mail.sent_at, mail.sender, mail.subject, mail.body, label,
             guess.probabilities[label], 1 - guess.probabilities["other"], guess.reason, companies[0].text if companies else "", roles[0].text if roles else "", decision,
             None if decision == "review" else label))
        email_id = cur.lastrowid
        if decision == "auto":
            application_id = target.application_id or self.add_application(target.company, target.role, actor="model")
            self.add_event(application_id, label, mail.sent_at, "model", email_id)
        elif decision == "review":
            self.db.execute("INSERT INTO reviews (email_id, why, candidates, created_at) VALUES (?, ?, ?, ?)",
                            (email_id, why, json.dumps(best), now()))
        return decision

    # ------------------------------------------------------------ 人来确认

    def open_reviews(self) -> list[dict]:
        out = self.rows(
            """SELECT r.id, r.why, r.candidates, m.id AS email_id, m.sent_at, m.sender, m.subject, m.body, m.label,
                      m.confidence, m.reason, m.company_guess, m.role_guess
               FROM reviews r JOIN emails m ON m.id = r.email_id WHERE r.status = 'open'
               ORDER BY m.job DESC, m.sent_at, r.id""")
        company = {a.id: a.company for a in self.applications()} if out else {}
        for r in out:
            r["candidates"] = json.loads(r["candidates"])
            same = {company[i] for i in r["candidates"]}
            if len(same) == 1:
                r["company_guess"] = same.pop()             # 用申请表里的写法
            # 岗位名对不上，多半是同一家公司的另一个岗位，所以默认建议新建一个申请
            r["suggest_new"] = not r["candidates"] or ROLE_MISMATCH in r["why"]
        return out

    def confirm(self, review_id: int, label: str, application_id: int | None = None, company: str = "", role: str = "") -> int | None:
        """人的决定。label 是正确的类别；other 表示和求职进展无关。

        给 application_id 就记到这个申请上；给 company 就新建一个申请。返回申请的编号。
        """
        if label not in LABELS:
            raise ValueError(f"没有这个类别：{label}")
        with self.transaction():
            r = self.db.execute(
                """SELECT r.status, m.id, m.sent_at, m.company_guess FROM reviews r JOIN emails m ON m.id = r.email_id
                   WHERE r.id = ?""", (review_id,)).fetchone()
            if r is None or r["status"] != "open":
                raise ValueError(f"没有这条待确认，或者已经处理过了：{review_id}")
            if label != "other":
                if application_id is None:
                    application_id = self.add_application(company or r["company_guess"], role, actor="human")
                a = self.db.execute("SELECT company_id FROM applications WHERE id = ?", (application_id,)).fetchone()
                if a is None:
                    raise ValueError(f"没有这个申请：{application_id}")
                self.add_event(application_id, label, r["sent_at"], "human", r["id"])
                if r["company_guess"] and not self.book.find(r["company_guess"])[:1] == [(a["company_id"], 1.0)]:
                    self._learn_name(a["company_id"], r["company_guess"])
            else:
                application_id = None
            self.db.execute("UPDATE emails SET final_label = ? WHERE id = ?", (label, r["id"]))
            self.db.execute("UPDATE reviews SET status = 'done', closed_at = ? WHERE id = ?", (now(), review_id))
        return application_id

    def _learn_name(self, company_id: int, name: str) -> None:
        """人确认过“这封邮件属于这家公司”，就记住邮件里的写法。

        只记和原来名字有点像的，或者缩写。完全不像的可能是找错了名字（比如把招聘网站当成公司）。
        """
        from .company import is_acronym, pair_features

        known = [r["name"] for r in self.db.execute("SELECT name FROM company_names WHERE company_id = ?", (company_id,))]
        for k in known:
            score = self.book.model.score(pair_features(name, k, self.book.words.idf))
            if score >= self.book.model.review or is_acronym(name, k):
                self._remember(company_id, name, "human")
                return

    def corrections(self) -> list[dict]:
        """人确认过的邮件，用来重新训练。"""
        return self.rows(
            """SELECT m.subject, m.body, m.final_label AS label FROM emails m JOIN reviews r ON r.email_id = m.id
               WHERE r.status = 'done' ORDER BY m.id""")

    # ------------------------------------------------------------ 表格

    def import_table(self, path: Path) -> dict:
        """导入申请表 CSV。第一行是列名，认得中文和英文的列名。没写日期的，当作还没投。"""
        names = {
            "company": {"company", "公司", "公司名", "公司名称", "employer"}, "role": {"role", "position", "title", "岗位", "职位", "岗位名称"},
            "applied_at": {"applied", "applied_at", "date", "date applied", "投递日期", "申请日期", "日期"},
            "channel": {"channel", "source", "渠道", "来源", "平台"}, "url": {"url", "link", "链接", "网址"},
            "note": {"note", "notes", "备注"},
        }
        count: Counter = Counter()
        with open(path, encoding="utf-8-sig", newline="") as f, self.transaction():
            reader = csv.DictReader(f)
            columns = {k: next((c for c in reader.fieldnames or [] if c.strip().lower() in v), None) for k, v in names.items()}
            if not columns["company"]:
                raise ValueError(f"找不到公司这一列。现在的列名是：{reader.fieldnames}")
            old = {(a.company_id, a.role) for a in self.applications()}
            for row in reader:
                r = {k: (row.get(c) or "").strip() if c else "" for k, c in columns.items()}
                if not r["company"]:
                    count["没有公司名，跳过"] += 1
                    continue
                key = (self.company(r.pop("company")), r["role"])
                if key in old:
                    count["已经有了，跳过"] += 1
                    continue
                old.add(key)
                name = self.db.execute("SELECT name FROM companies WHERE id = ?", (key[0],)).fetchone()["name"]
                self.add_application(name, actor="import", **r)
                count["新增"] += 1
        return dict(count)

    def export_table(self, path: Path) -> int:
        rows = self.board()
        with open(path, "w", encoding="utf-8-sig", newline="") as f:      # 带 BOM，Excel 打开不会乱码
            w = csv.writer(f)
            w.writerow(["公司", "岗位", "状态", "投递日期", "最近进展", "渠道", "链接", "备注"])
            for r in rows:
                w.writerow([r["company"], r["role"], r["status"], (r["applied_at"] or "")[:10], (r["last_at"] or "")[:10],
                            r["channel"], r["url"], r["note"]])
        return len(rows)

    def board(self) -> list[dict]:
        """看板：每个申请现在的状态。"""
        return self.rows(
            """SELECT a.id, c.name AS company, a.role, s.status, s.applied_at, s.last_at, a.channel, a.url, a.note,
                      CASE WHEN s.status IN ('applied', 'assessment', 'interview')
                           THEN CAST(julianday('now') - julianday(s.last_at) AS INTEGER) END AS days_quiet
               FROM applications a JOIN companies c ON c.id = a.company_id
               JOIN application_status s ON s.application_id = a.id
               ORDER BY COALESCE(s.last_at, '') DESC, a.id DESC""")

    def history(self, application_id: int) -> list[dict]:
        """一个申请发生过的所有事，包括撤销的。"""
        return self.rows(
            """SELECT e.id, e.type, e.happened_at, e.actor, m.subject, m.reason,
                      EXISTS (SELECT 1 FROM events u WHERE u.undoes = e.id) AS undone
               FROM events e LEFT JOIN emails m ON m.id = e.email_id
               WHERE e.application_id = ? AND e.type <> 'undo' ORDER BY e.happened_at, e.id""", application_id)
