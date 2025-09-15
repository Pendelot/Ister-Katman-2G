"""
Eğitilmiş LoRA adaptörünü kullanarak toplu yeniden yazım (etiketsiz).
Girdi (JSONL): ortak.ayarlar.INFER_GIRDI — her satırda en az 'kayit_id' ve 'cumle' (veya 'girdi').
Çıktı (JSONL): ortak.ayarlar.INFER_CIKTI — orijinal alanlar + 'k3_yeniden_yazim', 'k3_model'.
"""

import os
import json
from typing import Dict, Iterable, List

from ortak.ayarlar import (
    TEMEL_MODEL,
    MODEL_CIKTI_KLASORU,
    MAKS_GIRDI_UZUNLUK,
    MAKS_HEDEF_UZUNLUK,
    INFER_GIRDI,
    INFER_CIKTI,
)
from ortak.jsonl_yardim import jsonl_oku, jsonl_yaz

from betikler.egit_modul.tipler import EgitimAyar
from betikler.egit_modul.yeniden_yazici import YenidenYazici


def kayit_isle(yy: YenidenYazici, kayit: Dict) -> Dict:
    metin = (kayit.get("cumle") or kayit.get("girdi") or "").strip()
    if not metin:
        return kayit

    ears = yy.yeniden_yaz(metin, num_beams=5, emniyet=False, mod="beam")

    kayit["k3_model"] = os.path.basename(MODEL_CIKTI_KLASORU) or "flan-t5-base-lora"
    kayit["k3_yeniden_yazim"] = ears or "(boş çıktı)"
    kayit.setdefault("ears", ears)
    return kayit


def ana():
    if not os.path.isfile(INFER_GIRDI):
        raise FileNotFoundError(
            f"INFER_GIRDI bulunamadı: {INFER_GIRDI}\n"
            f"-> Bu yolu ortak/ayarlar.py'de güncelleyin veya dosyayı oluşturun."
        )

    yy = YenidenYazici(
        EgitimAyar(
            temel_model=TEMEL_MODEL,
            cikti_klasoru=MODEL_CIKTI_KLASORU,
            maks_girdi_uz=MAKS_GIRDI_UZUNLUK,
            maks_hedef_uz=MAKS_HEDEF_UZUNLUK,
            izinli_sozluk=set(),
        ),
        talimat_kullan=True,
    )

    yy.yukle(adaptor_klasoru=MODEL_CIKTI_KLASORU)

    ciktilar: List[Dict] = []
    for js in jsonl_oku(INFER_GIRDI):
        ciktilar.append(kayit_isle(yy, dict(js)))

    os.makedirs(os.path.dirname(INFER_CIKTI) or ".", exist_ok=True)
    jsonl_yaz(INFER_CIKTI, ciktilar)
    print(f"[✓] Yazıldı: {INFER_CIKTI} ({len(ciktilar)} satır)")


if __name__ == "__main__":
    ana()
