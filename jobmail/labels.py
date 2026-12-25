"""邮件的类别。"""

LABELS = ["applied", "assessment", "interview", "offer", "rejection", "other"]

ZH = {
    "applied": "已投递",
    "assessment": "笔试/测评",
    "interview": "面试",
    "offer": "录用",
    "rejection": "被拒",
    "other": "其他",
}

# 会改变申请状态的类别
STAGES = LABELS[:5]
