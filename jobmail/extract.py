"""从邮件里找公司名和岗位名。

一封邮件里，公司名可能出现在很多地方：发件人的名字、网址、主题、正文、落款。
每个地方找到一次就加几分，最后分数最高的就是答案。这样某一处写得奇怪，也不影响结果。
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

from .company import LEGAL_WORDS, clean_tokens, core_tokens
from .text import CJK, clean_body


@dataclass
class Found:
    text: str                                       # 找到的名字
    score: float                                    # 总分
    sources: list[str] = field(default_factory=list)  # 在哪些地方找到的


# ================================================================ 公司名

# 招聘系统和工具的名字。邮件是它们代发的，它们不是要找的公司
PLATFORMS = set(
    """
    greenhouse lever workday myworkday myworkdayjobs smartrecruiters icims taleo ashby ashbyhq workable breezy jobvite
    bamboohr successfactors connectats sap-ats recruitee teamtailor avature oracle phenom eightfold paradox hirevue hackerrank
    codility codesignal testgorilla shl karat coderpad leetcode nowcoder beisen ibeisen italent moka mokahr feishu dingtalk
    linkedin indeed glassdoor jobstreet jobsdb seek boss zhipin liepin 51job zhaopin lagou maimai shixiseng monster
    ziprecruiter wellfound angellist handshake calendly zoom teams microsoftteams google gmail googlemeet outlook hotmail
    qq foxmail yahoo icloud proton protonmail mailchimp sendgrid mandrill docusign hellosign eightfold gem stella
    """.split()
)
ZH_PLATFORMS = {"牛客", "牛客网", "北森", "北森测评", "智联", "智联招聘", "猎聘", "拉勾", "前程无忧", "实习僧", "腾讯会议", "直聘",
                "飞书", "钉钉", "微信", "企业微信", "赛码", "赛码网", "赛码笔试"}

# 公司名后面常常跟着的词，去掉
TAIL = set(
    """
    careers career recruiting recruitment recruiter recruiters talent team hr hiring jobs job acquisition people
    notifications notification noreply application applications candidate candidates interview interviews via
    human resources support admin operations staffing assessment assessments update
    """.split()
)
# 看起来像名字、其实不是公司的词
NOT_COMPANY = set(
    """
    a an the this that these those it we our you your i my he she they us all any some no yes
    hi hello hey dear thanks thank regards sincerely best cheers congratulations welcome unfortunately please
    application applications position role vacancy job jobs opening opportunity internship intern interview
    assessment test challenge offer update status follow up next step steps round stage
    summer winter spring fall autumn graduate programme program campus early university professional
    january february march april may june july august september october november december
    monday tuesday wednesday thursday friday saturday sunday today tomorrow
    data software machine learning product business marketing senior junior principal staff lead
    analyst engineer scientist developer manager assistant specialist consultant designer associate researcher
    technical tech employment coding online video phone virtual skills typing case study take home homework work sample final first
    second third panel walk recruitment recruiter hiring decision verbal formal revised conditional signing letter contract
    confirmation reminder action required request ai phd msc postponed cancelled upcoming next last special latest free
    lunch payroll parking travel dress questions question answers details information info welcome hr admin question quick news good great congrats system security account profile
    python sql java excel english chinese cv resume ceo cto hr id ref re fw fwd
    important information regarding about following your talent human resources people team
    """.split()
)
SMALL = r"(?:of|and|the|&|for|de|la|du|von)"
# 一个词：大写或数字开头，或者 eBay、iFlytek 这样。句号后面还有字母才算词的一部分（Booking.com），不然就是句子结束
WORD = r"(?:(?:[A-Z0-9]|[a-z]{1,2}[A-Z])(?:[\w&+'’-]|\.(?=\w)|(?<![\w&][A-Z])(?<=[A-Z])\.(?=\s?[A-Z]\.)|(?<=Inc)\.|(?<=Ltd)\.|(?<=Co)\.|(?<=Corp)\.)*)"
NAME = rf"({WORD}(?:\s+(?:{SMALL}\s+)?{WORD}){{0,5}}(?:, ?(?:Ltd|Inc|LLC|Limited|Bhd|Berhad)\b\.?)?)"

EN_SUBJECT = [
    (rf"\b[Yy]our {NAME} (?:application|interview|offer|candidacy|internship|account|assessment|coding|test|journey)\b", 2.0),
    (rf"\b(?:at|with|from|to|by|[Jj]oining|in|the) {NAME}\s*(?:$|[!.,:|(–-]| (?:was|is|has|careers|games|application|talent|team)\b)", 2.0),
    (rf"^(?:\W*(?:re|fwd?):\s*)?{NAME}\s*(?:[:|–]|- |\bx\b)", 1.5),
    (rf"[|–:-]\s*{NAME}\s*$", 1.0),
    (rf"^{NAME} (?:application|interview|assessment|careers|recruitment|recruiting|offer|coding|hiring|graduate|internship|"
     rf"take-home|newsletter|test|Application|Interview|Talent|Careers|Recruiting|Recruitment)\b", 1.5),
]
EN_BODY = [
    (rf"\binterest(?:ed)? in (?:joining |working (?:at|for) |the )?{NAME}", 2.0),
    (rf"\b[Yy]our {NAME} (?:application|interview|offer|account|assessment)\b", 1.5),
    (rf"\bthe {NAME} (?:careers|graduate|internship|summer|winter|talent|portal|team|recruitment|founders|website|hiring|family)\b", 2.0),
    (rf"\b(?:apply|applied|applying|application|submission|candidacy|cv|resume)\b[^.\n]{{0,60}}?\b(?:to|at|with) {NAME}", 2.0),
    (rf"\b(?:position|role|internship|openings?|friend|friends|opportunit(?:y|ies)|job|careers?|vacancy|post|place|future|offer|"
     rf"employment|interview(?:ing)?|working|life|team|here|spot)\b[^.\n]{{0,25}}?\b(?:at|with|from) {NAME}", 2.0),
    (rf"\b(?:joining|join|welcome to|behalf of|considering|chosen|choosing|consider) {NAME}", 2.0),
    (rf"\b(?:the )?{NAME} (?:Recruiting|Recruitment|Talent|Careers|Hiring|HR|People|University Recruiting|"
     rf"Human Resources|Recruiters?|Admissions)\b", 2.0),
    (rf"\b[Tt]he {NAME} [Tt]eam\b", 1.5),
    (rf"^{NAME} (?:has|have|would|is|was|viewed|received|sent|invited|will|uses|values)\b", 0.5),
    (rf"\b(?:at|on its way to|sent to|moved to|passed to|forwarded to) {NAME}(?=[.,!\n]|$)", 1.0),
    (rf"^(?:sincerely|regards|best|thanks|cheers|warmly|yours|kind regards|best regards|warm regards)[, ]*\n{NAME}\s*$", 0.7),
    (rf"^{NAME}\s*$", 0.4),
]
EN_SUBJECT = [(re.compile(p), w) for p, w in EN_SUBJECT]
EN_BODY = [(re.compile(p, re.M), w) for p, w in EN_BODY]

# ---- 中文名字没有大小写，要靠前后的词来判断边界
ZH_NAME = rf"([A-Z][A-Za-z0-9&.'-]*(?: [A-Z][A-Za-z0-9&.'-]*){{0,4}}|[{CJK}A-Za-z0-9·&()（）. -]{{2,24}}?)"
ZH_END = r"(?=的|了|查看|已|正在|诚挚|实习|人才|校园|校招|招聘|秋招|春招|社招|实习|岗位|职位|公司|人力|人事|HR|团队|技术团队|大家庭|网申|人才|管培|秋季|春季|暑期|研究生|\d{4}|[，。！!,、:：;；\s」】]|$)"
ZH_PATTERNS = [
    (rf"(?:感谢|谢谢|多谢)(?:您|你|阁下)?(?:对|投递|应聘|申请|关注|选择|报名|参加|报考|支持)了?{ZH_NAME}{ZH_END}", 2.0),
    (rf"(?:欢迎|诚邀|邀请)(?:您|你)?(?:加入|来到|参加|成为){ZH_NAME}{ZH_END}", 2.0),
    (rf"(?:加入|来自|投递|应聘|向|选择|参加|成为|进入|关于){ZH_NAME}{ZH_END}", 1.0),
    (rf"(?:^|[，。！!,、\s]){ZH_NAME}(?:\d{{4}} ?届|校园招聘|校招|招聘(?:团队|组|部|中心|办)|人力资源部?|人事部|公司|集团)", 1.5),
    (rf"(?:被|未通过|通过|录入|提交|我是|信任|支持|获得){ZH_NAME}{ZH_END}", 1.0),
    (rf"^{ZH_NAME}(?:的 ?HR|HR|诚挚邀请|诚邀|感谢您|感谢你|欢迎您|欢迎你|全体同事|实习生|招聘|开放日|交流会|发布了|人事|人力|想和|想与|想约|想邀请|邀请|笔试|面试|测评|录用|第[一二三]轮|校招|收到)", 1.5),
    (rf"[—–|｜-]\s*{ZH_NAME}\s*$", 0.7),
    (rf"(?:应聘公司|公司名称|公司|单位)[】:：]\s*{ZH_NAME}(?=[，。\s]|$)", 3.0),
]
ZH_PATTERNS = [(re.compile(p, re.M), w) for p, w in ZH_PATTERNS]
ZH_HEAD = re.compile(
    r"^(?:您|你|我们|我司|贵司|本公司|本|贵|该|此|对|的|在|到|于|与|和|是|为|请|了|由|从|将|一直以来|此次|本次|这次|我|他们|公司|关注|投递|应聘|申请|参加|加入|来自|欢迎|感谢|恭喜|通知|关于|邀请|选择|"
    r"成功|\d{4} ?届|\d{4} ?年?|[\s，。:：()（）·-])+"
)
ZH_TAIL = re.compile(
    r"(?:校园招聘|招聘|校招|社招|秋招|春招|春季|秋季|暑期|实习生?|笔试|面试|测评|考试|邀请函?|通知|结果|反馈|简历|投递|岗位|职位|团队|小组|组委会|人力资源部?|人事部|人事|HR|官方|官网|客服|助手|"
    r"公众号|股份有限公司|有限责任公司|有限公司|股份有限|有限责任|有限|人才库?|人才招聘|技术|招聘组|组|部|中心|办公室|专员|经理|\d{4} ?届|\d{4} ?年?|的|了|[\s，。:：()（）·-])+$"
)
ZH_NOT_COMPANY = re.compile(
    r"(?:您|你|我们|[一二三终初复]面|初试|复试|不|没|未|岗位|职位|面试|笔试|测评|简历|申请|投递|录用|入职|流程|时间|通知|邮件|链接|系统|平台|同学|老师|先生|女士|感谢|恭喜|遗憾|本次|环节|部门|经理|工程师|分析师|导师|信息|结果|候选人|推荐|"
    r"游戏|挑战赛|邀请|参加|欢迎|被|很|几个|机会|安排|联系|回复|查看|下载|登录|点击|资料|材料|附件|合同|试用|待遇|薪|考试|在线|成功|一位|一名|各位|大家|每|哪|什么|今天|明天|下周|这个|那个|[吗呢吧啊哦呀])"
)


def _key(name: str) -> str:
    """同一家公司的不同写法合到一起：Kestrel Robotics 和 kestrelrobotics.com。"""
    if re.search(f"[{CJK}]", name):
        return re.sub(r"\s", "", name.lower())
    return "".join(core_tokens(name))


def _clean_english(name: str) -> str:
    words = name.strip(" .,:;-–|'\"").split()
    if words and words[0].lower() == "the" and len(words) > 1:
        words = words[1:]
    words = [re.sub(r"['’]s$", "", w) for w in words]
    while words and re.sub(r"\W", "", words[-1].lower()) in TAIL | {"and", "of", "the", "for"}:
        words.pop()
    while words and words[-1].endswith((".", ",")) and words[-1].lower() not in {"inc.", "co.", "ltd.", "corp.", "bhd."}:
        words[-1] = words[-1][:-1]
    text = " ".join(words)
    tokens = clean_tokens(text)
    if not tokens or all(t in NOT_COMPANY or t in LEGAL_WORDS or t.isdigit() for t in tokens) or len("".join(tokens)) < 2:
        return ""
    if "".join(tokens) in PLATFORMS or tokens[0] in PLATFORMS:
        return ""
    return text


def _clean_chinese(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).strip()
    text = re.sub(rf"\([{CJK}]{{2,4}}\)", "", text)            # 鹿鸣科技（深圳）有限公司
    while True:
        shorter = ZH_TAIL.sub("", ZH_HEAD.sub("", text)).strip("()（）·-—_ ")
        if shorter == text:
            break
        text = shorter
    if len(text) < 2 or len(text) > 20 or ZH_NOT_COMPANY.search(text) or text in ZH_PLATFORMS:
        return ""
    if not re.search(f"[{CJK}]", text):
        return _clean_english(text)
    return text


class _Votes:
    def __init__(self):
        self.score: dict[str, float] = defaultdict(float)
        self.names: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.sources: dict[str, list[str]] = defaultdict(list)

    def add(self, name: str, weight: float, source: str, show: bool = True) -> None:
        key = _key(name) if name else ""
        if not key:
            return
        again = self.sources[key].count(source)
        self.score[key] += weight / (1 + again)         # 同一个地方反复出现，加的分越来越少
        self.sources[key].append(source)
        self.names[key][name] += weight if show else 0.01

    def result(self) -> list[Found]:
        out = []
        for key, score in self.score.items():
            name = max(self.names[key].items(), key=lambda x: (x[1], len(x[0])))[0]
            out.append(Found(name, round(score, 2), list(dict.fromkeys(self.sources[key]))))
        return sorted(out, key=lambda f: (-f.score, f.text))


def _domain_name(address: str) -> str:
    """careers@us.kestrel-robotics.com → kestrel-robotics；招聘系统的网址看前面的部分。"""
    m = re.search(r"([\w.+-]+)@([\w.-]+)", address)
    if not m:
        return ""
    user, host = m.group(1).lower(), m.group(2).lower().split(".")
    if len(host) >= 3 and host[-2] in {"com", "co", "org", "edu", "net", "gov", "ac"}:
        host = host[:-1]
    labels = [h for h in host[:-1] if h not in {"mail", "email", "careers", "jobs", "hr", "recruit", "talent", "e", "us", "eu",
                                                "notifications", "www", "apply", "candidates", "campus", "hire", "app", "no-reply", "shmail", "my", "sg", "cn"}]
    if not labels:
        return ""
    if labels[-1] in PLATFORMS or re.sub(r"\W|mail$|jobs$", "", labels[-1]) in PLATFORMS:
        rest = [h for h in labels[:-1] if not re.fullmatch(r"wd\d+|[a-z]{2}\d*", h)] + [user]
        rest = [r for r in rest if not re.search(r"no.?reply|donotreply|notif|careers?|jobs?|recruit|support|system|hr$|talent|invite|mailer|info", r)]
        return rest[0] if rest else ""
    return labels[-1]


SURNAMES = "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"


def _is_person(shown: str, sender: str) -> bool:
    """发件人的名字是不是人名？Claire Ng <claire@…> 是人名，Verve <no-reply@verve.com> 不是。"""
    shown = shown.strip()
    robot = re.search(r"(?i)\b(?:no-?reply|donotreply|hr|jobs?|careers?|campus|recruit\w*|talent|notice|service)@", sender)
    if re.fullmatch(rf"[{SURNAMES}][{CJK}]{{2}}", shown) and not re.search("[科网技行司团]", shown):
        return True
    if not robot and re.fullmatch(rf"(?:[小老][{CJK}]|[{SURNAMES}][{CJK}])", shown):
        return True
    if re.fullmatch(rf"(?:[{CJK}](?:老师|经理|总|工|女士|先生|小姐)|[{CJK}]{{2,3}}(?:老师|经理|女士|先生|小姐))", shown):
        return True
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", shown)]
    user = re.search(r"([\w.+-]+)@([\w.-]+)", sender)
    if not words or not user or not 1 <= len(words) <= 3:
        return False
    host = re.sub(r"\W", "", user.group(2).lower())
    if any(len(w) >= 4 and w in host for w in words):
        return False                                # 名字出现在网址里，是公司
    local = re.split(r"[._+-]", user.group(1).lower())
    return words[0] in local or (len(words) >= 2 and words[-1] in local)


def find_company(sender: str, subject: str, body: str) -> list[Found]:
    """返回按分数排好的候选公司名。第一个就是最可能的。"""
    votes = _Votes()
    subject = " ".join(unicodedata.normalize("NFKC", subject).split())
    body = clean_body(body)

    # 发件人
    shown = re.sub(r"<[^>]*>", "", sender).strip(" \"'")
    if shown and "@" not in shown:
        shown = re.sub(r"(?i)\s+(?:via|through|on behalf of|from)\s+[\w. ]+$", "", shown)
        inside = re.search(r"[(（]([^)）]{2,30})[)）]", shown)       # 李娜（比亚迪） → 比亚迪
        shown = inside.group(1) if inside else shown
        has_tail = bool(re.search(r"(?i)career|recruit|talent|hiring|\bhr\b|people|team|jobs|admissions|招聘|人力|人事|校招|hr", shown))
        for part in re.split(r"[|/]", shown):
            if _is_person(part, sender):
                continue
            name = _clean_chinese(part) if re.search(f"[{CJK}]", part) else _clean_english(part)
            votes.add(name, 2.5 if has_tail else 1.5, "发件人")

    # 主题
    for m in re.finditer(r"[【\[「《]([^】\]」》]{2,30})[】\]」》]", subject):
        part = m.group(1)
        votes.add(_clean_chinese(part) if re.search(f"[{CJK}]", part) else _clean_english(part), 2.5, "主题")
    for pattern, weight in EN_SUBJECT:
        for m in pattern.finditer(subject):
            votes.add(_clean_english(m.group(1)), weight, "主题")
    for pattern, weight in ZH_PATTERNS:
        for m in pattern.finditer(subject):
            votes.add(_clean_chinese(m.group(1)), weight, "主题")

    # 正文
    for pattern, weight in EN_BODY:
        for m in pattern.finditer(body):
            votes.add(_clean_english(m.group(1)), weight, "正文")
    if re.search(f"[{CJK}]", body):
        for pattern, weight in ZH_PATTERNS:
            for m in pattern.finditer(body):
                votes.add(_clean_chinese(m.group(1)), weight, "正文")

    # 收件人自己的名字不是公司
    greeting = re.search(r"(?im)^\s*(?:dear|hi|hello|hey)\s+([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)?)", body)
    if greeting:
        for key in {_key(greeting.group(1)), _key(greeting.group(1).split()[0])}:
            votes.score.pop(key, None)

    # 网址：能对上别的候选，就给它加分；对不上（比如中文公司用拼音网址），只当作最后的备选
    domain = _domain_name(sender)
    plain = re.sub(r"\W", "", domain)
    if len(plain) >= 2 and plain not in PLATFORMS and plain not in {"example", "test", "mail", "company", "service", "notice", "noreply"}:
        same = [k for k in votes.score if k == plain or k.replace("and", "") == plain
                or (min(len(k), len(plain)) >= 4 and (k.startswith(plain) or plain.startswith(k)))]
        if same:
            votes.score[max(same, key=lambda k: votes.score[k])] += 1.5
        else:
            votes.add(domain, 0.6, "网址")
    return votes.result()


# ================================================================ 岗位名

ROLE_HEAD = (
    r"(?:analyst|engineer|scientist|developer|manager|assistant|intern|internship|specialist|consultant|designer|"
    r"associate|administrator|architect|researcher|officer|coordinator|executive|trainee|director|tester|programmer|"
    r"writer|editor|accountant|lecturer|technician|representative|strategist|statistician|fellow|apprentice|lead|"
    r"owner|planner|auditor|advisor|buyer|teacher|tutor|program(?:me)?)"
)
ROLE_HEAD_RE = re.compile(rf"\b{ROLE_HEAD}s?\b", re.I)
# 岗位名里可以有的词：大写开头的词、of/and/for、&、括号、罗马数字、年份
ROLE_WORD = r"(?:[A-Z](?:[\w&/+#'’-]|\.(?=\w))*|of|and|in|for|&|/|-|–|\d{4}|\d{2}-\d{2}|\([^)\n]{1,40}\))"
ROLE_PHRASE = rf"((?:{ROLE_WORD},? ){{0,9}}{ROLE_WORD})"
# 岗位名里的词都是大写开头。遇到小写的词或标点，岗位名就结束了
ROLE_STOP = r"(?= +[a-z]|\s*[.,;:!?\n(]| [-–|]|$)"
# 第二个数字是加几分。同一处的几条规则都命中，分数会加起来
EN_ROLE = [
    (rf"\b(?:for|as|to|in|of|with|the|our|a|an|your) {ROLE_PHRASE} (?:position|role|vacancy|opening|opportunity|post|job|"
     rf"requisition|advert|contract)\b", 3.0),
    (rf"^{ROLE_PHRASE} (?:position|role|vacancy|opening|opportunity|post|job)\b", 2.0),
    (rf"\b(?:[Pp]osition|[Rr]ole|[Vv]acancy|[Jj]ob(?: [Tt]itle)?|[Pp]ost) ?(?:of|:|as|-) ?{ROLE_PHRASE}{ROLE_STOP}", 3.0),
    (rf"\b(?:for|as|to|about|become|hire an?|new) (?:the |our |a |an )?{ROLE_PHRASE}{ROLE_STOP}", 1.5),
    (rf"^(?:\W*(?:re|fwd?|RE|Re|Fwd?):\s*)?{ROLE_PHRASE}(?=\s*[:|–(,]| - | at |$)", 1.0),
    (rf"[|–:-] ?{ROLE_PHRASE}\s*(?=$|[,|(]| - )", 1.0),
    (rf"\b(?:applied for|considered for|recruiting for|hiring for|selected for|interview for|application for),? {ROLE_PHRASE}{ROLE_STOP}", 1.5),
]
EN_ROLE = [(re.compile(p, re.M), w) for p, w in EN_ROLE]
# 贪心匹配会把前面的词也带进来，比如 "Offer letter - ML Engineer"。这些词不属于岗位名，从它们后面开始算
ROLE_LEAD = re.compile(
    r"^.*\b(?:letter|proposal|homework|shortlisted|application|applied|interview|invitation|assessment|offer|update|test|"
    r"exam|hiring|selected|about|regarding|status|confirmation|position|role|of|for|as|to|your|new|re|the)\b[\s:–-]+(?=[A-Z])", re.I)

ZH_ROLE_HEAD = (
    r"(?:工程师|分析师|架构师|设计师|科学家|研究员|商业分析师?|数据分析师?|经理|专员|助理|实习生|管培生|培训生|顾问|主管|总监|讲师|会计|编辑|开发|运营|产品|测试|算法|"
    r"教师|客服|销售|策划|翻译|数据挖掘|机器学习|前端|后端|客户端|运维|质检员|审计|法务|文员|博士后|实习)"
)
ZH_ROLE_CHARS = rf"[{CJK}A-Za-z0-9+#/&().·\- ]"
ZH_ROLE = [
    (rf"(?:应聘职位|申请职位|应聘岗位|投递岗位|申请岗位|岗位名称|职位名称|职位|岗位|会议主题|第一志愿)(?:[】:：]|是|为)\s*({ZH_ROLE_CHARS}{{2,30}}?)(?=候选人|[，。,;；\n]|$)", 3.0),
    (rf"[「“\"]({ZH_ROLE_CHARS}{{2,30}}?)[」”\"](?:岗位|职位|一职|岗)", 3.0),
    (rf"(?:你的|您的)({ZH_ROLE_CHARS}{{2,30}}?)(?=申请|简历|投递|岗位|职位)", 2.0),
    (rf"(?:投递|应聘|申请|报名|担任|录用您?为|录用你?为|聘任?您?为|聘请您?(?:担任|为)|竞聘|成为|关于|作为|推荐|招|我是|您与|你与)(?:的|了|您|您的)?"
     rf"({ZH_ROLE_CHARS}{{2,30}}?)(?=岗位|职位|岗(?!位)|一职|这个|的|目前|状态|之|，|。|！|\n|$)", 2.0),
    (rf"^({ZH_ROLE_CHARS}{{2,24}}?)(?=岗位|职位|一职|岗(?!位)|笔试|面试|实习招聘|，投递|[（(])", 1.0),
    (rf"({ZH_ROLE_CHARS}{{2,24}}?)(?=岗位|职位|一职|岗(?!位))", 1.0),
    (rf"[-—|｜:：】]\s*({ZH_ROLE_CHARS}{{2,24}}?)\s*(?=$|[-—|｜【(（])", 1.0),
]
ZH_ROLE = [(re.compile(p, re.M), w) for p, w in ZH_ROLE]
# 岗位名前面的词。去掉它们，剩下的才是岗位名
ZH_ROLE_NOISE = re.compile(
    r"^.*(?:您|你|我们|我司|我行|本行|本公司|贵司|公司|的|了|在|为|请|由|从|到|于|与|将|这个|那个|位|一名|成功|投递|应聘|申请|参加|感谢|恭喜|关于|邀请|欢迎|"
    r"担任|成为|推荐|我是|作为|适合|完成|之内|觉得|很|\d{4} ?届?|年|校园招聘|校招|秋招|春招|春季|秋季|暑期|日常|统一|[，。:：()（）·])"
)


def _clean_role(text: str) -> str:
    """去掉编号、多余的标点。"""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\b(?:job|req(?:uisition)?|position|ref)?\s*(?:id|no|#)?[:#]?\s*[A-Z]{0,5}[-_/]?\d{5,}\w*\b", " ", text, flags=re.I)
    text = re.sub(r"\((?:id|ref|req)[^)]*\)", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" ,;:–-|/&.")
    text = re.sub(r"(?i)^(?:the|our|a|an|your|for|of|and)\s+", "", text)
    return re.sub(r"(?i)\s+(?:for|of|and|in|at|the)$", "", text).strip(" ,;:–-|/&.")


def find_role(subject: str, body: str, company: str = "") -> list[Found]:
    """返回按分数排好的候选岗位名。"""
    votes: dict[str, float] = defaultdict(float)
    shown: dict[str, str] = {}
    sources: dict[str, list[str]] = defaultdict(list)
    subject = " ".join(unicodedata.normalize("NFKC", subject).split())
    body = clean_body(body)
    if len(company) >= 3:   # 先把公司名拿掉，免得和岗位名粘在一起
        gone = re.compile(re.escape(unicodedata.normalize("NFKC", company)), re.I)
        subject, body = gone.sub(" ", subject), gone.sub(" ", body)

    def vote(text: str, weight: float, source: str, chinese: bool) -> None:
        text = _clean_role(text)
        if chinese:
            ends = [m.end() for m in re.finditer(ZH_ROLE_HEAD, text)]
            if not ends:
                return
            text = text[: ends[-1]]
            shorter = ZH_ROLE_NOISE.sub("", text).strip(" -—·")
            text = shorter if re.search(ZH_ROLE_HEAD, shorter) else text.strip(" -—·")
            if ZH_ROLE_NOISE.search(text):
                return
        else:
            shorter = _clean_role(ROLE_LEAD.sub("", text))
            text = shorter if ROLE_HEAD_RE.search(shorter) else text
            if not ROLE_HEAD_RE.search(text) or len(text.split()) > 12:
                return
            if len(text.split()) == 1 and text.lower() in {"intern", "internship", "program", "programme", "lead", "assistant"}:
                return
        key = re.sub(r"\W", "", text.lower())
        if not 2 <= len(key) <= 80:
            return
        votes[key] += weight / (1 + sources[key].count(source))
        sources[key].append(source)
        shown.setdefault(key, text)

    for text, source, extra in ((subject, "主题", 1.0), (body, "正文", 1.0)):
        for pattern, weight in EN_ROLE:
            for m in pattern.finditer(text):
                vote(m.group(1), weight * extra, source, chinese=False)
        if re.search(f"[{CJK}]", text):
            for pattern, weight in ZH_ROLE:
                for m in pattern.finditer(text):
                    vote(m.group(1), weight * extra, source, chinese=True)
    out = [Found(shown[k], round(v, 2), list(dict.fromkeys(sources[k]))) for k, v in votes.items()]
    return sorted(out, key=lambda f: (-f.score, -len(f.text)))
