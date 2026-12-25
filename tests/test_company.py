import pytest

from jobmail.company import clean_chinese, core_tokens, is_acronym, split_scripts
from jobmail.linker import CompanyBook, name_keys


@pytest.fixture(scope="module")
def book():
    b = CompanyBook()
    for i, name in enumerate(["AstraZeneca 阿斯利康", "Robert Bosch (M) Sdn Bhd", "Micron Technology", "Harbor Lane", "Intel", "字节跳动"], 1):
        b.add(i, name)
    return b


def test_legal_words_are_dropped_but_not_the_first_word():
    assert core_tokens("Harbor Lane Pte. Ltd.") == ("harbor", "lane")
    assert core_tokens("SAS Institute Inc.")[0] == "sas"


def test_mixed_name_is_split_into_two_halves():
    assert split_scripts("AstraZeneca 阿斯利康") == ("AstraZeneca", "阿斯利康")


def test_chinese_name_is_shortened():
    assert clean_chinese("阿斯利康（中国）有限公司") == "阿斯利康"
    assert clean_chinese("北京字节跳动科技有限公司").startswith("字节跳动")


@pytest.mark.parametrize("name, company", [
    ("AstraZeneca", 1), ("阿斯利康（中国）有限公司", 1), ("Bosch", 2), ("博世", 2), ("Harbor Lane Technologies Pte Ltd", 4), ("ByteDance", 6),
])
def test_same_company_in_other_spellings(book, name, company):
    found = book.find(name)
    assert found and found[0][0] == company and found[0][1] >= book.model.review


@pytest.mark.parametrize("name", ["Harbor Freight Tools", "Internal Revenue Service", "青云科技", "Macron"])
def test_other_companies_are_not_matched_automatically(book, name):
    assert all(p < book.model.auto for _, p in book.find(name))


def test_acronym_is_only_a_hint():
    assert is_acronym("LSEG", "London Stock Exchange Group")
    assert not is_acronym("ABC", "Harbor Lane")


def test_known_company_mentioned_in_text(book):
    assert book.mentioned("Claire from the Harbor Lane office") == [4]
    assert book.mentioned("我是字节跳动的招聘专员") == [6]
    assert book.mentioned("intelligent people") == []       # intel 只是另一个词的开头


def test_chinese_industry_words_after_the_same_name(book):
    b = CompanyBook()
    b.add(1, "松石数据 Turquoise Data")
    b.add(2, "平安")
    assert b.find("松石数据科技有限公司")[0] == (1, 0.9)
    assert b.find("平安科技")[0][1] < b.model.auto          # 只有两个字一样，不敢确定
    assert b.find("松石银行") == []


def test_place_words_are_dropped_only_after_a_rare_name(book):
    assert "intel" in name_keys("Intel Malaysia")
    assert name_keys("Air China") == {"airchina"} and name_keys("Bank of China") == {"bankofchina"}


def test_private_limited_is_a_legal_suffix():
    assert core_tokens("Shopee Singapore Private Limited") == ("shopee", "singapore")
    assert "private" in core_tokens("Private Health Group")
