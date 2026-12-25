"""命令行：python -m jobmail 命令

    demo                     建一个演示用的数据库（人和公司都是编的）
    table 文件.csv            导入申请表
    mail 文件.mbox            导入邮件（也可以是 .eml，或者装着它们的文件夹）
    board                    看每个申请的状态
    review                   在命令行里一封一封确认
    report                   看漏斗和其他分析
    history 编号              一个申请发生过的所有事
    undo 编号                 撤销一条记录
    export 文件.csv           导出看板
    web                      打开网页
    train                    用你确认过的邮件，重新训练分类模型
    explain "主题" "正文"      看模型怎么判断一封邮件
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import report
from .labels import LABELS, ZH
from .mailbox import read
from .tracker import Tracker

STATUS = {**ZH, "todo": "没投", "withdrawn": "已放弃"}


def table(rows: list[dict], columns: dict[str, str]) -> None:
    """打印对齐的表格。中文字占两格。"""
    def width(s: str) -> int:
        return sum(2 if ord(c) > 0x2E80 else 1 for c in s)

    body = [[str("" if r.get(k) is None else r.get(k)) for k in columns] for r in rows]
    heads = list(columns.values())
    sizes = [min(max(width(x) for x in col), 40) for col in zip(heads, *body)] if body else [width(h) for h in heads]
    for line in [heads, ["-" * s for s in sizes], *body]:
        cells = []
        for text, size in zip(line, sizes):
            while width(text) > size:
                text = text[:-1]
            cells.append(text + " " * (size - width(text)))
        print("  ".join(cells).rstrip())


def show_report(t: Tracker) -> None:
    r = report.everything(t)
    print("\n漏斗")
    table([{**x, "rate": f"{x['rate']:.0%}"} for x in r["funnel"]], {"stage": "阶段", "n": "数量", "rate": "占投递"})
    print("\n从投递到第一次回应")
    table([{**x, "type": ZH[x["type"]]} for x in r["waiting"]], {"type": "回应", "n": "数量", "median_days": "一般几天", "max_days": "最长几天"})
    print("\n渠道")
    table([{**x, "rate": f"{x['rate']:.0%}"} for x in r["channels"]], {"channel": "渠道", "n": "投递", "moved_on": "有测评或面试", "rate": "比例"})
    print(f"\n三十天没有消息的申请：{len(r['quiet'])} 个")


def review(t: Tracker) -> None:
    items = t.open_reviews()
    print(f"有 {len(items)} 封等你确认。直接按回车表示同意模型的建议，输入 q 退出。")
    names = {a.id: f"{a.company} / {a.role}" for a in t.applications()}
    for r in items:
        print("\n" + "=" * 60)
        print(f"{r['sent_at'][:10]}  {r['sender']}\n主题：{r['subject']}\n\n{r['body'][:600]}\n")
        print(f"原因：{r['why']}\n模型的建议：{ZH[r['label']]}（把握 {r['confidence']:.0%}）")
        text = input("类别？" + "  ".join(f"{i}={ZH[k]}" for i, k in enumerate(LABELS, 1)) + "：").strip()
        if text == "q":
            return
        label = LABELS[int(text) - 1] if text in "123456" and text else r["label"]
        if label == "other":
            t.confirm(r["id"], "other")
            continue
        for i, c in enumerate(r["candidates"], 1):
            print(f"  {i}. {names[c]}")
        print(f"  0. 新的申请：{r['company_guess'] or '？'} / {r['role_guess'] or '？'}")
        default = 0 if r["suggest_new"] else 1
        text = input(f"是哪个申请？（回车 = {default}）：").strip()
        if text == "q":
            return
        pick = int(text) if text.isdigit() else default
        if 1 <= pick <= len(r["candidates"]):
            t.confirm(r["id"], label, application_id=r["candidates"][pick - 1])
        else:
            company = input(f"公司名（回车 = {r['company_guess']}）：").strip() or r["company_guess"]
            role = input(f"岗位（回车 = {r['role_guess']}）：").strip() or r["role_guess"]
            t.confirm(r["id"], label, company=company, role=role)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m jobmail", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default="jobs.db", help="数据库文件，默认 jobs.db")
    sub = p.add_subparsers(dest="command", required=True, metavar="命令")
    for name in ("demo", "board", "review", "report", "train"):
        sub.add_parser(name)
    for name in ("table", "mail", "export"):
        sub.add_parser(name).add_argument("path", type=Path)
    for name in ("history", "undo"):
        sub.add_parser(name).add_argument("id", type=int)
    web = sub.add_parser("web")
    web.add_argument("--port", type=int, default=8000)
    e = sub.add_parser("explain")
    e.add_argument("subject")
    e.add_argument("body")
    a = p.parse_args(argv)
    try:
        return run(a)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f"出错了：{error}", file=sys.stderr)
        return 1


def run(a: argparse.Namespace) -> int:
    if a.command == "web":
        import uvicorn

        from .web import create_app

        print(f"打开浏览器：http://127.0.0.1:{a.port}    按 Ctrl+C 停止")
        uvicorn.run(create_app(a.db), host="127.0.0.1", port=a.port, log_level="warning")
        return 0
    if a.command == "demo":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from make_demo import make

        folder = Path("demo")
        print("演示邮箱：", make(folder))
        if Path(a.db).exists():
            raise ValueError(f"{a.db} 已经存在。先换个名字（--db 名字.db），或者自己删掉它")
        t = Tracker(a.db)
        print("申请表：", t.import_table(folder / "applications.csv"))
        print("邮件：", t.import_mails(read(folder / "inbox.mbox")))
        return 0

    t = Tracker(a.db)
    if a.command == "table":
        print(t.import_table(a.path))
    elif a.command == "mail":
        print(t.import_mails(read(a.path)))
    elif a.command == "board":
        rows = [{**r, "status": STATUS[r["status"]], "last_at": (r["last_at"] or "")[:10]} for r in t.board()]
        table(rows, {"id": "编号", "company": "公司", "role": "岗位", "status": "状态", "last_at": "最近", "days_quiet": "几天没消息"})
    elif a.command == "review":
        review(t)
    elif a.command == "report":
        show_report(t)
    elif a.command == "history":
        rows = [{**r, "type": ZH.get(r["type"], r["type"]), "undone": "已撤销" if r["undone"] else "",
                 "happened_at": r["happened_at"][:10]} for r in t.history(a.id)]
        table(rows, {"id": "编号", "happened_at": "日期", "type": "发生了什么", "actor": "谁记的", "subject": "邮件", "undone": ""})
    elif a.command == "undo":
        t.undo(a.id)
        print("已撤销")
    elif a.command == "export":
        print(f"导出了 {t.export_table(a.path)} 行")
    elif a.command == "train":
        from .train import train

        mine = t.corrections()
        _, info = train(mine, auto=t.classifier.auto)
        print(info)
    elif a.command == "explain":
        g = t.classifier.predict(a.subject, a.body)
        print(f"{ZH[g.label]}（把握 {g.confidence:.0%}）\n最看重的一句：{g.reason or '没有'}")
        for k, v in sorted(g.probabilities.items(), key=lambda x: -x[1]):
            print(f"  {ZH[k]}  {v:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
