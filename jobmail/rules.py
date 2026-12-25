"""关键词规则：最简单的做法，用来当对照组，也给模型当线索。

每条规则是一个常见说法。命中就给对应的类别加分，分数最高的类别就是答案。
"""

from __future__ import annotations

import re

from .labels import LABELS

RULES: dict[str, list[tuple[str, float]]] = {
    "rejection": [
        (r"\bunfortunately\b|\bregret(fully)?\b|\bsorry to (inform|say|tell)\b", 2.0),
        (r"\bnot (be )?(moving|move|proceed\w*|progress\w*|going) (forward|further|ahead)\b", 3.0),
        (r"\b(other|another) (candidates?|applicants?)\b", 2.0),
        (r"\bnot (been )?(selected|successful|shortlisted)\b|\bunsuccessful\b", 3.0),
        (r"\bno longer (under consideration|being considered|considering|hiring|recruiting)\b", 3.0),
        (r"\b(position|role|vacancy) (has|have) (now )?been (filled|closed|cancelled|withdrawn)\b", 2.5),
        (r"\bpursue other\b|\bnot (a|the right) (fit|match)\b|\bunable to (offer|move|progress)\b", 2.0),
        (r"很?遗憾|抱歉|无法(进入|继续|为您)|未能(进入|通过)|没有?(能)?通过|未通过", 2.0),
        (r"不(太)?(合适|匹配|符合)|其他候选人|已经?招满|感谢信", 2.0),
    ],
    "offer": [
        (r"\boffer letter\b|\b(pleased|delighted|happy|excited) to offer\b|\boffer of employment\b", 4.0),
        (r"\bemployment (contract|agreement)\b|\bextend an offer\b|\baccept (this|the|our) offer\b", 3.0),
        (r"\bjoining bonus|signing bonus|start date\b|\bbase salary\b", 1.5),
        (r"录用|意向书|聘用|入职|报到|三方协议|试用期", 2.5),
    ],
    "interview": [
        (r"\binterview\b", 1.5),
        (r"\b(invite|invitation|schedule|arrange|set up|book).{0,40}\b(interview|call|conversation|chat)\b", 2.5),
        (r"\b(phone screen|on-?site|hiring manager|your availability|meeting link|panel)\b", 1.5),
        (r"面试|面谈|初试|复试|[一二三终]面|约您|面试官", 2.0),
    ],
    "assessment": [
        (r"\b(online|technical|coding|aptitude|video) (assessment|test|challenge)\b", 3.0),
        (r"\b(assessment|hackerrank|codility|hirevue|testgorilla|shl|take.home|case study)\b", 2.0),
        (r"\b(complete|take|finish|start) (the|your|our|a|an) .{0,20}(test|assessment|challenge|exercise)\b", 2.0),
        (r"笔试|测评|机考|在线考试|作答|编程题|考试链接", 2.5),
    ],
    "applied": [
        (r"\b(received|got|have) your (application|cv|resume)\b", 3.0),
        (r"\bthank(s| you) for (applying|your application|submitting|your interest)\b", 1.5),
        (r"\bapplication (was |has been |is )?(successfully )?(submitted|received|sent|complete[d]?)\b", 3.0),
        (r"\b(application (received|confirmation)|under review)\b", 2.0),
        (r"(已|经)?收到.{0,6}(简历|申请|投递)|投递(成功|确认)|网申.{0,6}(完成|成功)|简历筛选", 2.5),
    ],
    "other": [
        (r"\bunsubscribe\b|\bnewsletter\b|\bjob alert\b|\bnew jobs\b|\bverify your email\b", 3.0),
        (r"\b(% off|coupon|discount|password|webinar|premium)\b|\bviewed your profile\b", 2.0),
        (r"退订|为您推荐|验证码|账单|快递|优惠|宣讲会|双选会", 2.5),
    ],
}
COMPILED = {k: [(re.compile(p, re.I), w) for p, w in v] for k, v in RULES.items()}


def rule_scores(subject: str, body: str) -> dict[str, float]:
    """每个类别得几分。主题命中算 1.5 倍。"""
    out = {}
    for label in LABELS:
        total = 0.0
        for pattern, weight in COMPILED[label]:
            if pattern.search(subject):
                total += 1.5 * weight
            elif pattern.search(body):
                total += weight
        out[label] = total
    return out


def classify_by_rules(subject: str, body: str) -> str:
    """只用规则分类。什么都没命中，就当作其他。"""
    scores = rule_scores(subject, body)
    best = max(LABELS, key=lambda k: scores[k])
    return best if scores[best] > 0 else "other"
