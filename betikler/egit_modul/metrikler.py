import re
from typing import Callable, Dict

import numpy as np
from transformers.trainer_utils import EvalPrediction

_RGX_METRIK = re.compile(r"(\d+(\.\d+)?)\s*(ms|s|mb|gb|kb|%|users?|req\/s)\b", re.I)


def _kalite_kriterleri(cumle: str) -> Dict[str, bool]:
    m = " " + (cumle or "").lower().strip() + " "
    tek = (" and/or " not in m) and (" shall " in m)
    olc = bool(_RGX_METRIK.search(m))
    dog = " shall " in m
    return {"tek": tek, "olc": olc, "dog": dog}


def compute_kalite(tokenizer) -> Callable[[EvalPrediction], Dict[str, float]]:
    def _fn(pred: EvalPrediction) -> Dict[str, float]:
        preds = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        labels = pred.label_ids.copy()
        labels[labels == -100] = tokenizer.pad_token_id

        p_txt = tokenizer.batch_decode(preds, skip_special_tokens=True)
        g_txt = tokenizer.batch_decode(labels, skip_special_tokens=True)

        n = max(1, len(p_txt))
        tek = sum(_kalite_kriterleri(t)["tek"] for t in p_txt) / n
        olc = sum(_kalite_kriterleri(t)["olc"] for t in p_txt) / n
        dog = sum(_kalite_kriterleri(t)["dog"] for t in p_txt) / n
        len_diff = float(
            np.mean([abs(len(p) - len(g)) for p, g in zip(p_txt, g_txt)])
        ) if g_txt else 0.0

        return {
            "tek_oran": float(tek),
            "olculebilir_oran": float(olc),
            "dogrulanabilir_oran": float(dog),
            "uzunluk_farki": len_diff,
        }

    return _fn
