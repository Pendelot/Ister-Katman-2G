"""
Veri doğrulama ve temizleme (kısıtsız sürüm):
- Artık hedef cümlenin (girdi ∪ izinli sözlük) kümesi içinde olma şartı yok.
- Sadece temel sağlık kontrolü yapılır: 'girdi' ve 'hedef' alanları mevcut ve boş değil mi?
- Uygun kayıtları yeni bir JSONL dosyasına yazar.

Kullanım:
    python -m betikler.veri_dogrula \
        --girdi veri/ciftler_train.jsonl \
        --cikti veri/ciftler_train_temiz.jsonl
"""

import argparse
import json
import os
from typing import Dict


def _satir_gecerli_mi(js: Dict) -> bool:
    """'girdi' ve 'hedef' alanları mevcut ve boş değilse True."""
    if not isinstance(js, dict):
        return False
    girdi = js.get("girdi", "")
    hedef = js.get("hedef", "")
    if not isinstance(girdi, str) or not isinstance(hedef, str):
        return False
    girdi = girdi.strip()
    hedef = hedef.strip()
    if not girdi or not hedef:
        return False
    return True


def dogrula_ve_kaydet(yol_girdi: str, yol_cikti: str, model_adi: str = None) -> Dict[str, int]:
    os.makedirs(os.path.dirname(yol_cikti) or ".", exist_ok=True)
    sayac = {"toplam": 0, "gecerli": 0, "gecersiz": 0}

    with open(yol_girdi, "r", encoding="utf-8") as fin, open(yol_cikti, "w", encoding="utf-8") as fout:
        for satir in fin:
            satir = satir.strip()
            if not satir:
                continue
            sayac["toplam"] += 1
            try:
                js = json.loads(satir)
            except Exception:
                sayac["gecersiz"] += 1
                continue

            if _satir_gecerli_mi(js):
                sayac["gecerli"] += 1
                fout.write(json.dumps(js, ensure_ascii=False) + "\n")
            else:
                sayac["gecersiz"] += 1

    return sayac


def _arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True, help="Girdi JSONL yolu")
    ap.add_argument("--cikti", required=True, help="Çıktı JSONL yolu")
    ap.add_argument("--model", default=None, help="Uyumluluk için mevcut; kullanılmıyor")
    return ap


if __name__ == "__main__":
    args = _arg_parser().parse_args()
    sonuc = dogrula_ve_kaydet(args.girdi, args.cikti, args.model)
    print(f"Özet: {sonuc}")
