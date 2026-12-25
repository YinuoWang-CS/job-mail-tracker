import pytest

from jobmail.extract import find_company, find_role


@pytest.mark.parametrize("sender, subject, body, company", [
    ("Harbor Lane via Greenhouse <no-reply@greenhouse.io>", "Next steps", "Hi Mina, please pick a time.", "Harbor Lane"),
    ("Claire Ng <claire.ng@pebbleroad.ai>", "Hello", "Thanks for your interest in Pebble Road.", "Pebble Road"),
    ("", "Your Quillfeather application", "Hi Mina,\nthank you for your time.", "Quillfeather"),
    ("", "Thanks for applying", "Dear Mina,\nWe appreciate your interest in joining AT&T. Your form is complete.", "AT&T"),
    ("", "Welcome", "We are happy that you want to work at Booking.com. Good luck!", "Booking.com"),
    ("hr@lumingtech.com", "【鹿鸣科技】面试安排", "您好，请准时参加。", "鹿鸣科技"),
    ("李娜（听雨医疗） <lina@tingyumed.com>", "你好", "方便电话聊聊吗？", "听雨医疗"),
    ("", "测评通知", "感谢您投递云麓银行2027届校园招聘。", "云麓银行"),
    ("陈思远 <hr@yunlubank.com>", "云麓银行想和你聊聊", "你好，周三有空吗？", "云麓银行"),
    ("", "鹿鸣科技（深圳）有限公司测评邀请", "请在三天之内完成。", "鹿鸣科技"),
    ("", "Your Saltmarsh Logistics Co., Ltd. application", "It came through.", "Saltmarsh Logistics Co., Ltd"),
])
def test_company(sender, subject, body, company):
    assert find_company(sender, subject, body)[0].text == company


def test_platform_is_not_the_company():
    assert find_company("LinkedIn <jobs@linkedin.com>", "New message", "Someone wrote to you.") == []


def test_receiver_is_not_the_company():
    assert all(f.text != "Mina" for f in find_company("", "Hello Mina", "Dear Mina,\nsee you soon."))


def test_pinyin_domain_is_only_a_fallback():
    found = find_company("hr@yunlubank.com", "进度", "您的简历已被云麓银行查看。")
    assert found[0].text == "云麓银行"


@pytest.mark.parametrize("subject, body, role", [
    ("Update", "Thank you for applying for the Junior Data Scientist position.", "Junior Data Scientist"),
    ("Offer letter - Data Engineer", "Please sign.", "Data Engineer"),
    ("Hi", "Your application for Business Analyst has been received.", "Business Analyst"),
    ("通知", "您投递的数据分析师岗位简历我们已经收到。", "数据分析师"),
    ("录用", "我们正式录用您担任算法工程师。", "算法工程师"),
    ("Update", "We have finished our selection for Data Engineer. I'm sorry to tell you the news.", "Data Engineer"),
    ("聊聊", "我们觉得你很适合测试开发工程师这个岗位。", "测试开发工程师"),
])
def test_role(subject, body, role):
    assert find_role(subject, body)[0].text == role


def test_no_role_is_better_than_a_wrong_one():
    assert find_role("Lunch on Friday", "Shall we go to the new place?") == []
