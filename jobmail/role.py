"""岗位名的比较：两个岗位名是不是同一个岗位？

    Data Analyst Intern  和  Data Analyst          级别不同 → 不是
    Software Engineer    和  SWE                   是
    数据分析师           和  Data Analyst          是
    Data Analyst (Remote), Summer 2027             多出来的说明不影响

做法：把岗位名拆成“级别”和“核心词”。级别要对得上，核心词要基本一样。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .company import CJK, fold

# 中文岗位名换成英文词。长的写在前面，先换长的
ZH_WORDS = {
    "数据产品经理": "data product manager", "数据科学家": "data scientist", "数据分析师": "data analyst", "数据分析": "data analyst",
    "数据挖掘": "data mining", "数据开发": "data engineer", "数据工程师": "data engineer", "数据标注": "data labeling",
    "数据运营": "data operations", "数据治理": "data governance", "数据库": "database", "大数据": "big data", "数据": "data",
    "商业分析师": "business analyst", "商业分析": "business analyst", "业务分析": "business analyst", "投资分析师": "investment analyst",
    "分析师": "analyst", "机器学习": "machine learning", "深度学习": "deep learning", "自然语言处理": "nlp", "人工智能": "ai",
    "算法": "algorithm", "软件": "software", "后端": "backend", "后台": "backend", "服务端": "backend", "前端": "frontend",
    "客户端": "client", "全栈": "fullstack", "测试开发": "test developer", "测试": "test", "运维": "devops", "安全": "security",
    "产品经理": "product manager", "产品运营": "product operations", "产品": "product", "运营": "operations", "市场": "marketing",
    "销售": "sales", "人力资源": "hr", "财务": "finance", "金融": "finance", "科技": "technology", "技术": "technology", "行政": "admin",
    "设计师": "designer", "架构师": "architect", "研究员": "researcher", "科研": "research", "研究": "research", "顾问": "consultant",
    "咨询": "consultant", "经理": "manager", "总监": "director", "主管": "supervisor", "专员": "specialist", "助理": "assistant",
    "讲师": "lecturer", "教师": "teacher", "编辑": "editor", "会计": "accountant", "审计": "auditor", "翻译": "translator",
    "工程师": "engineer", "工程": "engineer", "开发": "developer", "半导体": "semiconductor", "工艺": "process", "设备": "equipment",
    "质量": "quality", "供应链": "supply chain", "电商": "ecommerce", "管理培训生": "management trainee", "管培生": "management trainee",
    "培训生": "trainee", "实习生": "intern", "实习": "intern", "应届": "graduate", "校招": "graduate", "初级": "junior",
    "高级": "senior", "资深": "senior", "首席": "principal", "负责人": "lead", "组长": "lead", "兼职": "parttime",
}
ZH_RE = re.compile("|".join(sorted(map(re.escape, ZH_WORDS), key=len, reverse=True)))

SHORT = {
    "swe": "software engineer", "sde": "software engineer", "sdet": "test engineer", "qa": "test", "ds": "data scientist",
    "da": "data analyst", "ba": "business analyst", "bi": "business intelligence", "ml": "machine learning", "mle": "machine learning engineer",
    "pm": "product manager", "ra": "research assistant", "fe": "frontend", "be": "backend", "ux": "ux", "hr": "hr",
    "sr": "senior", "jr": "junior", "mgr": "manager", "eng": "engineer", "dev": "developer", "rd": "research", "mis": "mis",
}
SAME = {        # 同一个意思的不同词形
    "engineering": "engineer", "engineers": "engineer", "developer": "engineer", "development": "engineer", "developers": "engineer",
    "programmer": "engineer", "analytics": "analyst", "analysis": "analyst", "analysts": "analyst", "science": "scientist",
    "scientists": "scientist", "internship": "intern", "interns": "intern", "coop": "intern", "management": "manager",
    "designers": "designer", "testing": "test", "tester": "test", "consulting": "consultant", "researcher": "research",
    "operation": "operations", "trainees": "trainee", "traineeship": "trainee", "statistician": "statistics", "statistical": "statistics",
}
LEVELS = {
    "intern": "intern", "placement": "intern", "apprentice": "intern", "apprenticeship": "intern", "fellow": "intern",
    "junior": "junior", "graduate": "junior", "trainee": "junior", "entry": "junior", "associate": "junior", "fresh": "junior",
    "senior": "senior", "staff": "senior", "principal": "senior", "lead": "senior", "head": "senior", "director": "senior",
}
# 对区分岗位没有帮助的词
SKIP = set(
    """
    a an the of and for in at to or with on our job role position team level program programme scheme opportunity new
    summer winter spring fall autumn campus university undergrad undergraduate undergraduates masters master bachelor phd degree degrees
    students student current early careers career talent full time fulltime part parttime contract permanent temporary fixed term
    remote hybrid onsite office based multiple locations location global apac emea usa us uk i ii iii iv v 1 2 3
    january february march april may june july august september october november december
    """.split()
)


@dataclass(frozen=True)
class Role:
    level: str                  # intern、junior、senior，看不出来就是空的
    words: frozenset[str]       # 核心词


@lru_cache(maxsize=50_000)
def parse_role(text: str) -> Role:
    text = text.replace("Co-op", "coop").replace("R&D", "rd").replace("Full-stack", "fullstack").replace("Full Stack", "fullstack")
    text = ZH_RE.sub(lambda m: f" {ZH_WORDS[m.group()]} ", text)
    text = re.sub(rf"[{CJK}]+", " ", fold(text))
    text = re.sub(r"\bback[- ]end\b", "backend", text)
    text = re.sub(r"\bfront[- ]end\b", "frontend", text)
    text = re.sub(r"\be-?commerce\b", "ecommerce", text)
    tokens: list[str] = []
    for t in re.findall(r"[a-z][a-z+#]*|\d+", text):
        tokens += SHORT.get(t, t).split()
    tokens = [SAME.get(t, t) for t in tokens]
    found = [LEVELS[t] for t in tokens if t in LEVELS]
    level = next((k for k in ("intern", "senior", "junior") if k in found), "")
    words = frozenset(t for t in tokens if t not in SKIP and t not in LEVELS and not t.isdigit())
    return Role(level, words)


def role_similarity(a: str, b: str) -> float:
    """0 到 1。0.8 以上可以当作同一个岗位；级别冲突直接是 0。"""
    x, y = parse_role(a), parse_role(b)
    if "intern" in (x.level, y.level) and x.level != y.level:
        return 0.0                              # 实习和正式是两回事
    if {x.level, y.level} == {"junior", "senior"}:
        return 0.0
    if not x.words or not y.words:
        return 0.5 if x.words == y.words and x.level == y.level else 0.0
    both = len(x.words & y.words)
    small, large = sorted((len(x.words), len(y.words)))
    if both == 0:
        return 0.0
    inside, overlap = both / small, both / (small + large - both)
    score = 0.6 * inside + 0.4 * overlap
    if x.level != y.level:                      # 一个写了 junior，另一个没写：可能是同一个，扣一点
        score -= 0.1
    return round(max(score, 0.0), 3)
