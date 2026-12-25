import mailbox

import pytest

from jobmail.mailbox import parse, read

HEAD = b"From: Claire <c@harborlane.com>\r\nDate: Tue, 05 Jan 2027 17:30:00 +0800\r\nMessage-ID: <a1@x>\r\n"


def test_time_is_converted_to_utc():
    assert parse(HEAD + b"Subject: Hi\r\n\r\nhello").sent_at == "2027-01-05T09:30:00Z"


def test_encoded_subject_and_chinese_body():
    raw = HEAD + b"Subject: =?gb2312?B?w+bK1NH7x+s=?=\r\nContent-Type: text/plain; charset=gb2312\r\n\r\n" + "您好，请来面试".encode("gb2312")
    m = parse(raw)
    assert m.subject == "面试邀请"
    assert m.body == "您好，请来面试"


def test_wrong_charset_name_does_not_crash():
    raw = HEAD + b"Subject: x\r\nContent-Type: text/plain; charset=no-such-charset\r\n\r\n" + "录用通知".encode("utf-8")
    assert "录用通知" in parse(raw).body


def test_html_only_mail():
    m = parse(HEAD + b"Subject: x\r\nContent-Type: text/html; charset=utf-8\r\n\r\n<p>We <b>want</b> you</p>")
    assert " ".join(m.body.split()) == "We want you"


def test_reply_shares_the_thread():
    first = parse(HEAD + b"Subject: a\r\n\r\nx")
    second = parse(HEAD.replace(b"a1@x", b"a2@x") + b"In-Reply-To: <a1@x>\r\nSubject: Re: a\r\n\r\ny")
    assert second.thread == first.thread == "a1@x"


def test_mail_without_id_gets_the_same_id_every_time():
    raw = b"From: a@b.c\r\nDate: Tue, 05 Jan 2027 17:30:00 +0800\r\nSubject: x\r\n\r\nhello"
    assert parse(raw).message_id == parse(raw).message_id != parse(raw.replace(b"hello", b"bye")).message_id


def test_read_folder_with_both_formats(tmp_path):
    (tmp_path / "one.eml").write_bytes(HEAD + b"Subject: one\r\n\r\nx")
    box = mailbox.mbox(str(tmp_path / "two.mbox"))
    box.add(HEAD + b"Subject: two\r\n\r\ny")
    box.close()
    assert [m.subject for m in read(tmp_path)] == ["one", "two"]


def test_unknown_file_type(tmp_path):
    with pytest.raises(ValueError):
        list(read(tmp_path / "mail.pst"))
