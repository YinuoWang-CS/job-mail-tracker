"""下载重新训练和考试需要的公开数据到 data/external/（一共约 29 MB）。只想使用工具的话，不需要运行这个。

    python scripts/get_data.py

    equities.parquet        上市公司名单（FinanceDatabase，MIT 许可），用来考公司名匹配
    enron_spam_data.zip     Enron 公开邮件，用来练习和考试“普通邮件”
    my_rejections.csv       一位求职者公开的真实拒信，只用来考试
后两个不放进这个仓库，因为它们的许可不一样。文件固定在某一个版本，下载后核对 SHA-256。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from get_model import download, sha256  # noqa: E402

FOLDER = Path(__file__).resolve().parent.parent / "data" / "external"
RAW = "https://raw.githubusercontent.com/"
FILES = {
    "equities.parquet": (
        RAW + "JerBouma/FinanceDatabase/03b106a0ed9a6bf3ed72981bc5b92d7f9e5f9afb/compression/equities.parquet",
        "a58538772b6448c24a3c2ce43fc03e6256ced88ae6abd3a403caf759bba63074"),
    "enron_spam_data.zip": (
        RAW + "MWiechmann/enron_spam_data/e73c300263040f84b954e969ac06821c31cff47a/enron_spam_data.zip",
        "e994ad3c09fd7528b397e1f921742da5dd59f19695bc25cdb3617eb3ded17634"),
    "my_rejections.csv": (
        RAW + "HvyD/Rejection-Letter-Analysis/2b0784e39f7e601e97b709574d74274e22c6084d/data/my_rejections.csv",
        "6633ab3c5b6a393b9b16214a71d8624ce35243372fbceebab25d2253b7e2f8de"),
}


def main() -> int:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = FOLDER / name
        if path.exists() and sha256(path.read_bytes()) == expected:
            print("已经有了：", name)
            continue
        data = download(url)
        if sha256(data) != expected:
            print("文件内容和预期不一样，不使用：", name, file=sys.stderr)
            return 1
        path.write_bytes(data)
    print("完成，放在", FOLDER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
