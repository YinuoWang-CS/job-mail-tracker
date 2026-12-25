"""读练习邮件，把 {公司} {岗位} 这样的空位换成随机内容。

练习邮件是专门编写的，不是任何人的真实邮件。
    emails.*.txt  短邮件，说法尽量不一样，每个类别中英文各 40 封
    long.*.txt    又长又客气的邮件，和容易搞混的普通邮件（签证申请、体检结果、信用卡被拒……）
    extras.*.txt  客套话和页脚，随机加进去
格式见文件的开头：星号里的句子说明了这封邮件属于哪一类。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from .labels import LABELS

FOLDER = Path(__file__).resolve().parent.parent / "data" / "practice"

FILL = {
    "en": {
        "company": ["Harbor Labs", "Northwind", "Bluepine Analytics", "Orchid Bank", "Vertex Foods", "Lumina",
                    "Greenfield Energy", "Delta Freight", "Kite Mobility", "Acorn Health"],
        "role": ["Data Analyst", "Junior Data Scientist", "Software Engineer", "BI Developer", "Research Assistant",
                 "Marketing Intern", "Product Manager", "ML Engineer", "Data Engineer", "Business Analyst"],
        "name": ["Mei", "Yinuo", "Sam", "Alex", "Priya", "Daniel", "Nadia"],
        "date": ["12 March", "Friday", "3 May", "next Tuesday", "20 June", "Monday 14 April", "2027-03-18"],
        "time": ["2pm", "10:30", "3.15 pm", "9 am", "16:00"],
    },
    "zh": {
        "company": ["青云科技", "海蓝数据", "明德银行", "星桥网络", "远见医疗", "恒信物流", "白杨教育", "Orchid Bank",
                    "云帆汽车", "北辰能源"],
        "role": ["数据分析师", "算法工程师", "产品运营", "后端开发", "数据产品经理", "管培生", "BI 工程师", "测试工程师",
                 "数据开发", "商业分析"],
        "name": ["王一诺", "李明", "小陈", "张同学", "刘洋", "陈晨", "周小姐"],
        "date": ["3 月 12 日", "周五", "5 月 6 日", "下周二", "6 月 20 日", "4 月 14 日", "2027-03-18"],
        "time": ["14:00", "上午 10 点", "下午 3 点半", "19:00", "9:30"],
    },
}


@dataclass
class Practice:
    group: int                      # 同一封练习邮件的不同版本，编号一样
    lang: str
    label: str
    subject: str
    sentences: list[tuple[str, bool]]   # (句子, 是不是关键句)

    @property
    def body(self) -> str:
        return "\n".join(s for s, _ in self.sentences)


def _lines(name: str) -> list[str]:
    text = (FOLDER / name).read_text(encoding="utf-8")
    return [x.strip() for x in text.split("\n") if x.strip() and not x.startswith("#")]


def load_practice(copies: int = 3, seed: int = 0) -> list[Practice]:
    """每封练习邮件做 copies 个版本：第一个保持原样，后面的随机加几句客套话和页脚。"""
    rng = random.Random(seed)
    out: list[Practice] = []
    group = 0
    for lang in ("en", "zh"):
        extras = _lines(f"extras.{lang}.txt")
        label = ""
        for line in _lines(f"emails.{lang}.txt") + _lines(f"long.{lang}.txt"):
            if line.startswith("["):
                label = line.strip("[]")
                if label not in LABELS:
                    raise ValueError(f"练习邮件里有不认识的类别：{label}")
                continue
            subject, body = line.split(" || ", 1)
            parts = [(p.strip().strip("*"), p.strip().startswith("*")) for p in body.split(" | ")]
            for copy in range(copies):
                fill = {k: rng.choice(v) for k, v in FILL[lang].items()}
                sentences = list(parts)
                if copy:
                    more = [(s, False) for s in rng.sample(extras, rng.randint(1, 5))]
                    cut = rng.randint(0, 1)
                    sentences = more[:cut] + sentences + more[cut:]
                out.append(Practice(
                    group, lang, label, _fill(subject, fill), [(_fill(s, fill), key) for s, key in sentences],
                ))
            group += 1
    return out


def _fill(text: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text
