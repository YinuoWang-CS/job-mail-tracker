"""句子向量：把一段文字变成 384 个数字，意思相近的文字，数字也相近。

模型是 multilingual-e5-small（微软，MIT 许可，支持约 100 种语言），用 8 位整数压缩过，118 MB。
中文和英文用同一个模型，“很遗憾，您没有通过”和“we won't be moving forward”会离得很近。
只需要 onnxruntime 和 tokenizers，不需要 PyTorch，也不需要显卡。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent.parent / "models"
MODEL, TOKENIZER = FOLDER / "e5-small.onnx", FOLDER / "e5-small-tokenizer.json"
SIZE = 384
MAX_TOKENS = 256        # 大约 190 个英文单词或 250 个汉字，结论一般都在前面


class ModelMissing(RuntimeError):
    pass


class Encoder:
    def __init__(self, threads: int = 0):
        if not MODEL.exists() or not TOKENIZER.exists():
            raise ModelMissing("还没有下载模型。请先运行：python scripts/get_model.py")
        import onnxruntime
        from tokenizers import Tokenizer

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def __call__(self, texts: list[str], batch: int = 32) -> np.ndarray:
        """返回 (句子数, 384)。先按长度排序再分批，短句子不用陪长句子补空白。"""
        if not texts:
            return np.zeros((0, SIZE), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), SIZE), dtype=np.float32)
        for start in range(0, len(order), batch):
            rows = order[start : start + batch]
            # e5 训练时，每段文字前面都有 "query: "，用的时候也要一样
            coded = self.tokenizer.encode_batch(["query: " + texts[i] for i in rows])
            ids = np.array([c.ids for c in coded], dtype=np.int64)
            mask = np.array([c.attention_mask for c in coded], dtype=np.int64)
            hidden = self.session.run(
                None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            )[0]
            mean = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            out[rows] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
        return out


@lru_cache(maxsize=1)
def default_encoder() -> Encoder:
    return Encoder()
