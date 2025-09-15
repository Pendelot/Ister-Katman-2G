import os
import sys
import torch
from typing import TYPE_CHECKING

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if KOK not in sys.path:
    sys.path.insert(0, KOK)

if TYPE_CHECKING:
    from ayarlar import (  # type: ignore
        TEMEL_MODEL_ADI,
        VAR_SAYILAN_ADAPTOR_DIZINI,
        MAKS_GIRDI_UZUNLUK,
        MAKS_HEDEF_UZUNLUK,
        IZINLI_SOZLUK,
    )


def _guvenli_ayar_cek():
    try:
        from ortak.ayarlar import (
            TEMEL_MODEL,
            MODEL_CIKTI_KLASORU,
            MAKS_GIRDI_UZUNLUK,
            MAKS_HEDEF_UZUNLUK,
            IZINLI_SOZLUK,
        )

        return TEMEL_MODEL, MODEL_CIKTI_KLASORU, MAKS_GIRDI_UZUNLUK, MAKS_HEDEF_UZUNLUK, IZINLI_SOZLUK
    except Exception:
        pass
    try:
        from ayarlar import (  # type: ignore
            TEMEL_MODEL_ADI,
            VAR_SAYILAN_ADAPTOR_DIZINI,
            MAKS_GIRDI_UZUNLUK,
            MAKS_HEDEF_UZUNLUK,
            IZINLI_SOZLUK,
        )

        return TEMEL_MODEL_ADI, VAR_SAYILAN_ADAPTOR_DIZINI, MAKS_GIRDI_UZUNLUK, MAKS_HEDEF_UZUNLUK, IZINLI_SOZLUK
    except Exception:
        pass
    return (
        "google/flan-t5-small",
        os.path.join("modeller", "flan_t5_lora"),
        512,
        256,
        set(),
    )


TEMEL_MODEL, MODEL_CIKTI_KLASORU, MAKS_GIRDI_UZUNLUK, MAKS_HEDEF_UZUNLUK, IZINLI_SOZLUK = _guvenli_ayar_cek()
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
