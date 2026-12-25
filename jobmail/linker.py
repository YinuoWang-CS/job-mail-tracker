"""这封邮件说的是哪个申请？

先认公司，再认岗位：
    1. 同一串来回的邮件，以前认过，就是同一个申请
    2. 把找到的公司名和申请表里的公司比较（写法不同、中英文不同也能认）
    3. 同一家公司投了几个岗位时，再比较岗位名。分不清就交给人，不猜
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from .company import (CJK, PLACE_WORDS, NameIndex, PairModel, WordCounts, best_match, clean_chinese, core_tokens,
                      load_aliases, split_scripts)
from .extract import Found
from .role import parse_role, role_similarity

SAME_ROLE = 0.8         # 岗位名至少要这么像，才算同一个岗位
SURE_COMPANY = 2.0      # 公司名的证据分不低于它，才敢新建申请
FIRST_HALF = 0.95       # 只写了名字前半部分时，有多像
ROLE_MISMATCH = "岗位名对不上"


@dataclass
class Application:
    id: int
    company_id: int
    company: str
    role: str
    status: str = "applied"


@dataclass
class Link:
    kind: str                                       # sure 确定；new 新的申请；unsure 要人看
    application_id: int | None = None
    company: str = ""                               # 新申请用的公司名
    role: str = ""
    why: str = ""
    candidates: list[int] = field(default_factory=list)


def name_keys(name: str) -> set[str]:
    """一个公司名能用来查找的几种写法。中英混写的名字，两半都能用。"""
    latin, chinese = split_scripts(name)
    keys = set()
    if len(clean_chinese(chinese)) >= 2:
        keys.add(clean_chinese(chinese))
    tokens = core_tokens(latin)
    if len("".join(tokens)) >= 2:
        keys.add("".join(tokens))
    # 去掉最后面的国家和城市：AstraZeneca China → AstraZeneca。
    # 剩下的词要足够少见才行，不然 Air China 会变成 Air，Bank of China 会变成 Bank of
    short = tokens
    while len(short) > 1 and short[-1] in PLACE_WORDS:
        short = short[:-1]
    if short != tokens and max(_words().idf(t) for t in short) >= RARE:
        keys.add("".join(short))
    return keys


RARE = 8.0      # 大约是：在 4.7 万家公司里，用到这个词的不到 45 家


@lru_cache(maxsize=1)
def _words() -> WordCounts:
    return WordCounts.load()


# 中文公司名后面常见的行业词。松石数据 和 松石数据科技 是同一家
ZH_GENERIC = re.compile(
    r"(?:科技|技术|信息|网络|文化|传媒|数据|软件|智能|电子|实业|发展|国际|咨询|服务|教育|医疗|健康|管理|商务|贸易|投资|产业|系统|创新|互联|在线|股份|集团|控股)+")


def _chinese_similarity(a: str, b: str) -> float:
    """一个名字是另一个的开头，多出来的部分只有行业词：很可能是同一家。

    共同部分只有两个字时不敢确定（平安 和 平安科技），交给人看。
    """
    short, long_ = sorted((a, b), key=len)
    if len(short) < 2 or not long_.startswith(short) or not ZH_GENERIC.fullmatch(long_[len(short):] or "科技"):
        return 0.0
    return 0.9 if len(short) >= 3 else 0.6


class CompanyBook:
    """认识的公司，和它们的各种写法。"""

    def __init__(self, aliases: list[tuple[str, str, list[str]]] | None = None):
        self.keys: dict[str, int] = {}                  # 写法 → 公司编号
        self.latin: list[tuple[str, int]] = []          # 英文写法，用来做模糊匹配
        self.groups: dict[str, list[str]] = {}          # 对照表：任何一种写法 → 这家公司的所有写法
        for en, zh, others in load_aliases() if aliases is None else aliases:
            names = [n for n in [en, zh, *others] if n]
            for n in names:
                for k in name_keys(n):
                    self.groups.setdefault(k, names)
        self.words, self.model = _words(), PairModel.load()
        self._index: NameIndex | None = None

    def spellings(self, name: str) -> list[str]:
        """这个名字，加上对照表里它的其他写法。"""
        out = [name]
        for k in name_keys(name):
            out += [n for n in self.groups.get(k, []) if n not in out]
        return out

    def add(self, company_id: int, name: str) -> None:
        for n in self.spellings(name):
            for k in name_keys(n):
                self.keys.setdefault(k, company_id)
            latin = split_scripts(n)[0]
            if core_tokens(latin):
                self.latin.append((latin, company_id))
        self._index = None

    def find(self, name: str) -> list[tuple[int, float]]:
        """返回 [(公司编号, 有多像 0 到 1)]，从高到低。"""
        for n in self.spellings(name):
            for k in name_keys(n):
                if k in self.keys:
                    return [(self.keys[k], 1.0)]
        best: dict[int, float] = self._first_half(name)
        chinese = clean_chinese(split_scripts(name)[1])
        if len(chinese) >= 2:
            for k, company in self.keys.items():
                p = _chinese_similarity(chinese, k)
                if p:
                    best[company] = max(best.get(company, 0.0), p)
        latin = split_scripts(name)[0]
        if not core_tokens(latin) or not self.latin:
            return sorted(best.items(), key=lambda x: -x[1])
        if self._index is None:
            self._index = NameIndex([n for n, _ in self.latin], self.words)
        for c in best_match(self._index, self.model, latin):
            company = self.latin[c.index][1]
            best[company] = max(best.get(company, 0.0), c.score)
        return sorted(best.items(), key=lambda x: -x[1])

    def _first_half(self, name: str) -> dict[int, float]:
        """只写了名字的前半部分，邮箱网址常常这样：infineon → Infineon Technologies，pebbleroad → Pebble Road Analytics。

        这部分要足够少见，而且只对得上一家公司。不给 1.0，因为 Ping An 和 Ping An Technology 可能是两家。
        """
        short, hits = "".join(core_tokens(split_scripts(name)[0])), set()
        for latin, company in self.latin:
            tokens = core_tokens(latin)
            for k in range(1, len(tokens)):
                if "".join(tokens[:k]) == short and max(self.words.idf(t) for t in tokens[:k]) >= RARE:
                    hits.add(company)
        return {company: FIRST_HALF for company in hits} if len(hits) == 1 else {}

    def mentioned(self, text: str) -> list[int]:
        """邮件里直接出现了哪些认识的公司。只看不容易弄错的写法：英文至少 4 个字母，中文至少 2 个字。"""
        words = " " + " ".join(core_tokens(re.sub(rf"[{CJK}]", " ", text))) + " "
        found = {i for n, i in self.latin if len("".join(core_tokens(n))) >= 4 and f" {' '.join(core_tokens(n))} " in words}
        found |= {i for k, i in self.keys.items() if re.fullmatch(f"[{CJK}]{{2,}}", k) and k in text}
        return sorted(found)


def written_roles(text: str, applications: list[Application]) -> list[int]:
    """哪些申请的岗位名，原样写在邮件里。返回申请的编号。

    先找长的名字，找到就盖住，这样“数据产品经理”不会又当成“产品经理”。
    前后的词也要看：表里是 Data Analyst，邮件里写的是 Data Analyst Intern，不是同一个岗位。
    """
    def plain(s: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", s).lower().split())

    text, found = plain(text), []
    for a in sorted(applications, key=lambda a: -len(a.role)):
        name = plain(a.role)
        if len(name) < (3 if re.search(f"[{CJK}]", name) else 5):
            continue                                        # 太短的名字容易碰巧出现，比如 QA
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", text):
            before = re.search(rf"(?:[a-z]+[\s-]?|[{CJK}]{{1,3}})$", text[: m.start()])
            after = re.match(rf"[\s-]?(?:[a-z]+|[{CJK}]{{1,3}})", text[m.end():])
            around = (before.group() if before else "") + name + (after.group() if after else "")
            if parse_role(around).level == parse_role(name).level:
                found.append(a.id)
                break
        text = text.replace(name, "·" * len(name))
    return found


def link(label: str, companies: list[Found], roles: list[Found], text: str, book: CompanyBook,
         applications: list[Application], same_thread: int | None = None) -> Link:
    if same_thread is not None:
        return Link("sure", same_thread, why="同一串来回的邮件")
    role = roles[0].text if roles else ""
    guess = companies[0].text if companies else ""

    # ---- 哪家公司
    scored: dict[int, float] = {}
    for f in companies[:3]:
        trust = min(f.score / SURE_COMPANY, 1.0)            # 只在一个地方出现过的名字，打个折扣
        for company, p in book.find(f.text)[:3]:
            p = p if p >= FIRST_HALF else p * (0.6 + 0.4 * trust)   # 写法对得上的，不打折
            scored[company] = max(scored.get(company, 0.0), p)
    if not any(p >= book.model.review for p in scored.values()):
        for company in book.mentioned(text):
            scored[company] = max(scored.get(company, 0.0), 0.6)
    ranked = sorted(scored.items(), key=lambda x: -x[1])
    likely = [c for c, p in ranked if p >= book.model.review]
    mine = [a for a in applications if a.company_id in likely]

    if not likely:
        if not guess:
            return Link("unsure", role=role, why="邮件里找不到公司名")
        if label == "applied" and companies[0].score >= SURE_COMPANY:
            return Link("new", company=guess, role=role, why="申请表里没有这家公司")
        return Link("unsure", company=guess, role=role, why="申请表里没有这家公司")
    top, p = ranked[0]
    if p < book.model.auto or (len(ranked) > 1 and ranked[1][1] >= book.model.auto):
        return Link("unsure", company=guess, role=role, why="公司名不能确定", candidates=[a.id for a in mine])

    # ---- 哪个岗位
    mine = [a for a in applications if a.company_id == top]
    ids = [a.id for a in mine]
    company = mine[0].company if mine else guess
    written = written_roles(text, mine)
    if not role and len(written) == 1:
        return Link("sure", written[0], company, why="邮件里写着这个岗位名")
    if not role:
        waiting = [a for a in mine if a.status not in ("rejection", "withdrawn")]
        if len(mine) == 1 or (len(waiting) == 1 and label != "applied"):
            return Link("sure", (waiting or mine)[0].id, company, why="这家公司只有一个申请")
        return Link("unsure", company=company, why="这家公司投了几个岗位，邮件里没有写是哪个", candidates=ids)
    like = sorted(((max(role_similarity(r.text, a.role) for r in roles[:3]) if a.role else 0.5, a) for a in mine), key=lambda x: -x[0])
    good = [(s, a) for s, a in like if s >= SAME_ROLE]
    if good and (len(good) == 1 or good[0][0] - good[1][0] >= 0.1):
        return Link("sure", good[0][1].id, company, role, "公司和岗位都对得上")
    if good:
        return Link("unsure", company=company, role=role, why="有几个很像的岗位", candidates=[a.id for _, a in good])
    if label == "applied" and like and like[0][0] < 0.5:
        return Link("new", company=company, role=role, why="同一家公司的新岗位")
    if len(mine) == 1 and like and like[0][0] >= 0.5:
        return Link("sure", mine[0].id, company, role, "这家公司只有一个申请，岗位名也接近")
    if len(written) == 1:
        return Link("sure", written[0], company, role, "邮件里写着这个岗位名")
    return Link("unsure", company=company, role=role, why=ROLE_MISMATCH, candidates=ids)
