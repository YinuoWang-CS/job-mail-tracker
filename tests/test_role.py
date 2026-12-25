import pytest

from jobmail.linker import Application, written_roles
from jobmail.role import role_similarity


@pytest.mark.parametrize("a, b", [
    ("Software Engineer", "SWE"), ("数据分析师", "Data Analyst"), ("Data Analyst (Remote), Summer 2027", "Data Analyst"),
    ("后端开发工程师", "Backend Developer"), ("Data Analytics Internship", "数据分析实习生"), ("ML Engineer", "Machine Learning Engineer"),
])
def test_same_role(a, b):
    assert role_similarity(a, b) >= 0.8


@pytest.mark.parametrize("a, b", [
    ("Data Analyst", "Data Analyst Intern"), ("Senior Data Engineer", "Junior Data Engineer"), ("Data Scientist", "Data Analyst"),
    ("数据分析师", "数据分析实习生"), ("Data Engineer", "Data Analyst"), ("管培生", "产品经理"),
])
def test_different_role(a, b):
    assert role_similarity(a, b) < 0.8


def test_order_does_not_matter():
    assert role_similarity("Data Engineer", "Senior Data Engineer") == role_similarity("Senior Data Engineer", "Data Engineer")


@pytest.mark.parametrize("text, roles, expected", [
    ("数据开发工程师 at Whitetower Energy: our decision", ["数据分析实习生", "数据开发工程师"], [2]),     # 中英文混写
    ("您应聘的高级数据分析师岗位", ["数据分析师"], []),                                               # 级别不同
    ("您投递的数据产品经理岗位", ["产品经理", "数据产品经理"], [2]),                                    # 短的藏在长的里面
    ("We are hiring a Data Analyst Intern", ["Data Analyst"], []),
    ("The Data  Analyst\nrole", ["Data Analyst", "Data Engineer"], [1]),                            # 换行和多余的空格
    ("Metadata Analysts wanted", ["Data Analyst"], []),
    ("Your QA task", ["QA", "Data Analyst"], []),                                                     # 太短，可能是碰巧
    ("Data Analyst or Data Engineer", ["Data Analyst", "Data Engineer"], [1, 2]),
])
def test_role_written_in_the_mail(text, roles, expected):
    mine = [Application(i, 1, "x", r) for i, r in enumerate(roles, 1)]
    assert sorted(written_roles(text, mine)) == expected
