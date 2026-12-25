from jobmail.text import clean_body, html_to_text, language, split_sentences


def test_html_becomes_plain_text_without_scripts():
    text = html_to_text("<style>p{color:red}</style><p>Hi&nbsp;Mei,</p><script>alert(1)</script><p>You &amp; me</p>")
    assert "color" not in text and "alert" not in text
    assert "You & me" in text


def test_quoted_old_mail_is_removed():
    body = "Thanks, see you then!\n\nOn Mon, 4 Jan 2027 at 10:00, Claire <c@x.com> wrote:\n> Unfortunately we are full on Friday"
    assert clean_body(body) == "Thanks, see you then!"


def test_chinese_quoted_mail_is_removed():
    assert "遗憾" not in clean_body("好的，周五见！\n发件人：小林\n很遗憾周四没有时间")


def test_whole_mail_is_kept_when_it_starts_with_a_quote_mark():
    assert clean_body("> 只有这一行") == "> 只有这一行"


def test_language():
    assert language("We would like to meet you") == "en"
    assert language("您好，请参加 Data Analyst 岗位的面试") == "zh"


def test_sentences_in_both_languages():
    assert split_sentences("We met on 3.5 days. It was great! See you") == ["We met on 3.5 days.", "It was great!", "See you"]
    assert split_sentences("您好！恭喜通过。\n请回复") == ["您好!", "恭喜通过。", "请回复"]
