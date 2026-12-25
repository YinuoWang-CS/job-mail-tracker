import pytest
from fastapi.testclient import TestClient

from conftest import FakeClassifier
from jobmail.web import create_app

MAIL = b"From: Harbor Lane <no-reply@greenhouse.io>\r\nMessage-ID: <w1@x>\r\nDate: Tue, 05 Jan 2027 17:30:00 +0800\r\n"


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path / "web.db", FakeClassifier()))


def test_import_confirm_and_undo_through_the_page(client):
    r = client.post("/api/import?name=t.csv", content="公司,岗位,投递日期\nHarbor Lane,Data Analyst,2027-01-01\n".encode())
    assert r.json() == {"新增": 1}
    r = client.post("/api/import?name=m.eml", content=MAIL + b"Subject: interview 0.5 | Harbor Lane: Data Analyst\r\n\r\nLet's meet")
    assert r.json()["等你确认"] == 1
    review = client.get("/api/reviews").json()[0]
    assert review["candidates"][0]["company"] == "Harbor Lane"
    assert client.post(f"/api/reviews/{review['id']}", json={"label": "interview", "application_id": 1}).json() == {"application_id": 1}
    assert client.get("/api/board").json()[0]["status"] == "interview"
    event = client.get("/api/history/1").json()[-1]
    assert client.post(f"/api/undo/{event['id']}", json={}).json() == {"ok": True}
    assert client.get("/api/board").json()[0]["status"] == "applied"


def test_mistakes_get_a_clear_message(client):
    r = client.post("/api/reviews/99", json={"label": "offer"})
    assert r.status_code == 400 and "待确认" in r.json()["detail"]
    assert client.post("/api/import?name=x.exe", content=b"x").status_code == 400


def test_other_websites_cannot_read_the_mail(client):
    """别的网站把自己的域名指到 127.0.0.1，浏览器会带上它的域名，这里要拒绝。"""
    assert client.get("/api/reviews", headers={"host": "evil.example"}).status_code == 400


def test_page_never_puts_mail_text_into_html(client):
    page = client.get("/")
    assert page.status_code == 200 and "Content-Security-Policy" in page.headers
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert risky not in page.text
