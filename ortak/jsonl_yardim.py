import json
import os
from typing import Dict, Iterable


def jsonl_oku(yol: str):
    with open(yol, "r", encoding="utf-8") as f:
        for satir in f:
            s = satir.strip()
            if s:
                yield json.loads(s)


def jsonl_yaz(yol: str, kayitlar: Iterable[Dict]):
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        for k in kayitlar:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
