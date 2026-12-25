"""做一个演示用的邮箱和申请表。人、公司、邮件都是编的。

    python scripts/make_demo.py            生成 demo/ 文件夹：inbox.mbox、applications.csv、answers.json

里面故意放了真实邮箱会有的麻烦：
    同一家公司的几种写法、中英文混写、一家公司投两个岗位、邮件顺序打乱、
    同一封邮件出现两次、很多无关的邮件、公司回信比“已收到申请”还早
"""

from __future__ import annotations

import csv
import json
import mailbox
import random
import sys
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXTS = ROOT / "data" / "demo"

# （申请表里的写法，邮件里会出现的写法，网址，语言）
COMPANIES = [
    ("Harbor Lane", ["Harbor Lane", "Harbor Lane Pte Ltd", "Harbor Lane Technologies"], "harborlane.com", "en"),
    ("Quillfeather", ["Quillfeather", "Quillfeather Inc."], "quillfeather.io", "en"),
    ("Marigold Payments Sdn Bhd", ["Marigold Payments", "Marigold Payments (M) Sdn. Bhd."], "marigoldpay.com", "en"),
    ("Tern & Tide", ["Tern & Tide", "Tern and Tide"], "ternandtide.com", "en"),
    ("Oakhurst Semiconductor", ["Oakhurst Semiconductor", "Oakhurst Semiconductor Malaysia"], "oakhurstsemi.com", "en"),
    ("Pebble Road Analytics", ["Pebble Road Analytics", "Pebble Road"], "pebbleroad.ai", "en"),
    ("Zephyrine Health", ["Zephyrine Health", "Zephyrine Health Ltd"], "zephyrine.health", "en"),
    ("Brackenfield Insurance", ["Brackenfield Insurance", "Brackenfield Insurance Berhad"], "brackenfield.com.my", "en"),
    ("Lanternfish Games", ["Lanternfish Games", "Lanternfish"], "lanternfish.gg", "en"),
    ("Copperwell Robotics", ["Copperwell Robotics", "Copperwell Robotics GmbH"], "copperwell.de", "en"),
    ("Juniper Vale Foods", ["Juniper Vale Foods", "Juniper Vale Foods Group"], "junipervale.com", "en"),
    ("Saltmarsh Logistics", ["Saltmarsh Logistics", "Saltmarsh Logistics Co., Ltd."], "saltmarsh.sg", "en"),
    ("Nimbus Orchard", ["Nimbus Orchard", "Nimbus Orchard Pte. Ltd."], "nimbusorchard.com", "en"),
    ("Hollowbrook Bank", ["Hollowbrook Bank", "Hollowbrook Bank Group"], "hollowbrook.com", "en"),
    ("Fernwick Education", ["Fernwick Education", "Fernwick Education Ltd."], "fernwick.edu.sg", "en"),
    ("Redtail Mobility", ["Redtail Mobility", "Redtail Mobility Services"], "redtailmobility.com", "en"),
    ("Silverbirch Research", ["Silverbirch Research", "Silverbirch Research Institute"], "silverbirch.org", "en"),
    ("Thistledown Media", ["Thistledown Media", "Thistledown"], "thistledown.co", "en"),
    ("松石数据 Turquoise Data", ["松石数据", "松石数据科技有限公司", "Turquoise Data"], "turquoisedata.cn", "zh"),
    ("鹿鸣科技", ["鹿鸣科技", "鹿鸣科技（深圳）有限公司"], "lumingtech.com", "zh"),
    ("云麓银行", ["云麓银行", "云麓银行股份有限公司"], "yunlubank.com", "zh"),
    ("青橙出行 Greenorange", ["青橙出行", "青橙出行有限公司"], "greenorange.cn", "zh"),
    ("观澜半导体", ["观澜半导体", "观澜半导体有限公司"], "guanlansemi.com", "zh"),
    ("听雨医疗", ["听雨医疗", "听雨医疗集团"], "tingyumed.com", "zh"),
    ("星屿文化", ["星屿文化", "星屿文化传媒有限公司"], "xingyu-culture.com", "zh"),
    ("白塔能源 Whitetower Energy", ["白塔能源", "Whitetower Energy", "白塔能源集团"], "whitetower-energy.com", "zh"),
]
ROLES = {
    "en": ["Data Analyst", "Data Analyst Intern", "Junior Data Scientist", "Data Engineer", "Machine Learning Engineer",
           "Business Intelligence Analyst", "Backend Engineer", "Research Assistant", "Product Analyst", "Software Engineer"],
    "zh": ["数据分析师", "数据分析实习生", "算法工程师", "数据开发工程师", "后端开发工程师", "数据产品经理", "商业分析师", "测试开发工程师"],
}
RECRUITERS = {"en": ["Claire Ng", "Marcus Webb", "Aisha Rahman", "Tom Fuller", "Hana Mori"], "zh": ["周婷", "刘经理", "小林", "陈思远"]}
ATS = ["greenhouse.io", "hire.lever.co", "ashbyhq.com", "smartrecruiters.com"]
WAIT = {"applied": (0, 2), "assessment": (4, 12), "interview": (6, 16), "offer": (5, 12), "rejection": (6, 25)}


def load(lang: str) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list] = {}
    label = ""
    for line in (TEXTS / f"messages.{lang}.txt").read_text(encoding="utf-8").split("\n"):
        if line.startswith("["):
            label = line.strip("[]")
        elif line and not line.startswith("#"):
            subject, body = line.split(" || ", 1)
            out.setdefault(label, []).append((subject, "\n".join(p.strip() for p in body.split("|"))))
    return out


def path_of(rng: random.Random) -> list[str]:
    """一个申请会经历什么。大约三分之一没有下文，这和真实情况差不多。"""
    steps = ["applied"] if rng.random() < 0.9 else []           # 有的公司不发确认信
    if rng.random() < 0.34:
        return steps
    if rng.random() < 0.42:
        return steps + ["rejection"]
    if rng.random() < 0.6:
        steps.append("assessment")
        if rng.random() < 0.3:
            return steps + ["rejection"]
    steps.append("interview")
    if rng.random() < 0.45:
        steps.append("interview")
    return steps + rng.choice([["rejection"], ["rejection"], ["offer"], []])


def make(folder: Path, seed: int = 7) -> dict:
    rng = random.Random(seed)
    texts = {"en": load("en"), "zh": load("zh")}
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    applications, mails = [], []

    for table_name, spellings, domain, lang in COMPANIES:
        for role in rng.sample(ROLES[lang], 2 if rng.random() < 0.35 else 1):
            applied = start + timedelta(days=rng.randint(0, 70), hours=rng.randint(0, 14))
            app = {"company": table_name, "role": role, "applied_at": applied.strftime("%Y-%m-%d"), "in_table": rng.random() < 0.8,
                   "channel": rng.choice(["LinkedIn", "官网", "JobStreet", "内推"]), "emails": []}
            when, thread, recruiter = applied, None, rng.choice(RECRUITERS[lang])
            for step in path_of(rng):
                low, high = WAIT[step]
                when += timedelta(days=rng.randint(low, high), minutes=rng.randint(5, 600))
                name = rng.choice(spellings)
                # 中文公司偶尔用英文发信
                write = "en" if lang == "zh" and not any("\u4e00" <= c <= "\u9fff" for c in name) else lang
                subject, body = rng.choice(texts[write][step])
                mails.append(message(rng, write, step, subject, body, name, role, domain, recruiter, when, len(mails), thread))
                app["emails"].append(mails[-1]["id"])
                if step == "interview" and thread is None:
                    thread = mails[-1]["id"]                    # 面试以后，招聘的人会接着这封邮件往下写
            app["steps"] = [m["label"] for m in mails if m["id"] in app["emails"]]
            app["in_table"] |= not app["emails"]                # 一封邮件都没有的，只能靠申请表知道
            applications.append(app)

    for _ in range(90):                                         # 无关的邮件
        lang = rng.choice(["en", "en", "zh"])
        subject, body = rng.choice(texts[lang]["other"])
        when = start + timedelta(days=rng.randint(0, 120), minutes=rng.randint(0, 1400))
        mails.append(message(rng, lang, "other", subject, body, "", rng.choice(ROLES[lang]), "", "", when, len(mails), None))

    folder.mkdir(parents=True, exist_ok=True)
    order = mails + rng.sample(mails, 12)                       # 有 12 封出现两次
    rng.shuffle(order)
    path = folder / "inbox.mbox"
    path.unlink(missing_ok=True)
    box = mailbox.mbox(str(path))
    for m in order:
        box.add(m["raw"])
    box.close()
    with open(folder / "applications.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["公司", "岗位", "投递日期", "渠道"])
        for a in applications:
            if a["in_table"]:
                w.writerow([a["company"], a["role"], a["applied_at"], a["channel"]])
    answers = {
        "applications": applications,
        "mails": {m["id"]: {"label": m["label"], "company": m["company"], "role": m["role"]} for m in mails},
    }
    (folder / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"申请": len(applications), "已经在表里": sum(a["in_table"] for a in applications), "邮件": len(mails),
            "求职进展": sum(m["label"] != "other" for m in mails), "重复的邮件": 12}


def message(rng, lang, label, subject, body, company, role, domain, recruiter, when, n, thread) -> dict:
    fill = {"company": company, "role": role, "name": "Mina" if lang == "en" else "林一", "recruiter": recruiter,
            "date": (when + timedelta(days=6)).strftime("%d %B" if lang == "en" else "%m 月 %d 日").lstrip("0"),
            "time": rng.choice(["10:00", "14:30", "16:00"])}
    for k, v in fill.items():
        subject, body = subject.replace("{" + k + "}", v), body.replace("{" + k + "}", v)
    if label == "other":
        sender = rng.choice(["Newsletter <news@mailer.example>", "notifications@service.example", "Lin <lin@friends.example>"])
    elif label in ("applied", "assessment", "rejection"):
        team = f"{company} Careers" if lang == "en" else f"{company}招聘"
        ats = f"{company} <no-reply@{rng.choice(ATS)}>" if lang == "en" else f"{company} <notice@mail.beisen.com>"
        sender = rng.choice([f"{team} <careers@{domain}>", ats, f"no-reply@{domain}"])
    else:
        sender = f"{recruiter} <{recruiter.split()[0].lower() if lang == 'en' else 'hr'}@{domain}>"
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = sender, "mina@example.com", subject
    msg["Date"], msg["Message-ID"] = format_datetime(when), f"<demo-{n:04d}@example.com>"
    if thread:
        msg["In-Reply-To"] = msg["References"] = f"<{thread}>"
    msg.set_content(body)
    return {"id": f"demo-{n:04d}@example.com", "label": label, "company": company, "role": role if label != "other" else "", "raw": msg}


if __name__ == "__main__":
    print(make(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo"))
