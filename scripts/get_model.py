"""下载句子向量模型 multilingual-e5-small（118 MB，MIT 许可）到 models/ 文件夹。

    python scripts/get_model.py

只取两个数据文件：模型和分词表。下载后核对 SHA-256，和预期不一样就不用。
第一个地址是 npm 上打包好的同一份文件，第二个是 Hugging Face 上的原始文件。
"""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "models"
FILES = {
    "e5-small.onnx": ("model_quantized.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
    "e5-small-tokenizer.json": ("tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
}
NPM = "https://registry.npmjs.org/dsh-plugin-discover-model/-/dsh-plugin-discover-model-0.1.0.tgz"
HUGGING_FACE = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str) -> bytes:
    print("下载", url)
    with urllib.request.urlopen(url, timeout=60) as r:
        total, parts, done = int(r.headers.get("Content-Length") or 0), [], 0
        while chunk := r.read(1 << 20):
            parts.append(chunk)
            done += len(chunk)
            print(f"\r  {done / 1e6:.0f} MB" + (f" / {total / 1e6:.0f} MB" if total else ""), end="", flush=True)
    print()
    return b"".join(parts)


def from_npm() -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(download(NPM)), mode="r:gz") as tar:
        # 只读需要的两个文件，不解压整个包，也不运行包里的任何程序
        return {name: tar.extractfile(f"package/{source}").read() for name, (source, _) in FILES.items()}


def from_hugging_face() -> dict[str, bytes]:
    return {
        "e5-small.onnx": download(HUGGING_FACE + "onnx/model_quantized.onnx"),
        "e5-small-tokenizer.json": download(HUGGING_FACE + "tokenizer.json"),
    }


def main() -> int:
    if all((FOLDER / n).exists() and sha256((FOLDER / n).read_bytes()) == h for n, (_, h) in FILES.items()):
        print("模型已经下载好了")
        return 0
    for get in (from_npm, from_hugging_face):
        try:
            data = get()
        except (OSError, tarfile.TarError, KeyError) as error:
            print("没有下载成功：", error)
            continue
        wrong = [n for n, (_, h) in FILES.items() if sha256(data[n]) != h]
        if wrong:
            print("文件内容和预期不一样，不使用：", wrong)
            continue
        FOLDER.mkdir(exist_ok=True)
        for name, content in data.items():
            (FOLDER / name).write_bytes(content)
        print("完成，放在", FOLDER)
        return 0
    print("两个地址都不行。请检查网络后再试", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
