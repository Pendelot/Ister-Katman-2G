import os
import re
import sys
import pathlib
from typing import Dict

_PROJE_KOK = pathlib.Path(__file__).resolve().parents[1]
if str(_PROJE_KOK) not in sys.path:
    sys.path.insert(0, str(_PROJE_KOK))

_ETIKET_RGX = re.compile(r"\s*\[(TEK|OLCULEBILIR|DOGRULANABILIR|NET)\]\s*", re.I)

try:
    from ayarlar import TEMEL_MODEL_ADI as _TMA  # type: ignore
except Exception:
    _TMA = "google/flan-t5-small"

try:
    from ayarlar import VAR_SAYILAN_ADAPTOR_DIZINI as _VAD  # type: ignore
except Exception:
    _VAD = os.path.join("modeller", "flan_t5_lora")

TEMEL_MODEL_ADI = _TMA
VAR_SAYILAN_ADAPTOR_DIZINI = _VAD


def temizle_cikti(metin: str) -> str:
    s = (metin or "").strip()
    s = _ETIKET_RGX.sub(" ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def kalite_kriterleri(cumle: str) -> Dict[str, bool]:
    m = (cumle or "").strip()
    ml = " " + m.lower() + " "

    tek = (" and/or " not in ml) and (" shall " in ml)
    olc = bool(
        re.search(r"(\d+(\.\d+)?)\s*(ms|s|mb|gb|kb|%|users?|req\/s|°c|c|v|a)\b", ml)
    )
    dog = " shall " in ml

    return {
        "tek_yukumluluk": tek,
        "olculebilir": olc,
        "dogrulanabilir": dog,
    }
