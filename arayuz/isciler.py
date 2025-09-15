from __future__ import annotations

import os
import csv
import json
import traceback
from typing import Dict, Any, Iterable, List

from PySide6.QtCore import QThread, Signal

from betikler.egit_modul.tipler import EgitimAyar
from betikler.egit_modul.yeniden_yazici import YenidenYazici
from betikler.egit_modul.ayar_kaynagi import (
    TEMEL_MODEL,
    MODEL_CIKTI_KLASORU,
    MAKS_GIRDI_UZUNLUK,
    MAKS_HEDEF_UZUNLUK,
    IZINLI_SOZLUK,
)


def _jsonl_okuyucu(yol: str) -> Iterable[Dict[str, Any]]:
    with open(yol, "r", encoding="utf-8") as f:
        for satir in f:
            s = satir.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except Exception:
                continue


def _jsonl_yazici(yol: str, kayitlar: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        for k in kayitlar:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")


def _csv_okuyucu(yol: str) -> Iterable[Dict[str, Any]]:
    with open(yol, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            yield dict(row)


def _csv_yazici(yol: str, kayitlar: Iterable[Dict[str, Any]]) -> None:
    kayitlar_list: List[Dict[str, Any]] = list(kayitlar)
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    if not kayitlar_list:
        with open(yol, "w", encoding="utf-8") as f:
            f.write("")
        return
    alanlar = sorted({k for r in kayitlar_list for k in r.keys()})
    with open(yol, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=alanlar)
        wr.writeheader()
        for r in kayitlar_list:
            wr.writerow(r)


def _oku_genel(yol: str) -> Iterable[Dict[str, Any]]:
    ext = (os.path.splitext(yol)[1] or "").lower()
    if ext == ".jsonl":
        yield from _jsonl_okuyucu(yol)
    elif ext == ".csv":
        yield from _csv_okuyucu(yol)
    else:
        yield from _jsonl_okuyucu(yol)


def _yaz_genel(yol: str, kayitlar: Iterable[Dict[str, Any]]) -> None:
    ext = (os.path.splitext(yol)[1] or "").lower()
    if ext == ".jsonl":
        _jsonl_yazici(yol, kayitlar)
    elif ext == ".csv":
        _csv_yazici(yol, kayitlar)
    else:
        _jsonl_yazici(yol, kayitlar)


class YenidenYazIsci(QThread):
    """
    Girdi (JSONL/CSV) -> EARS cümlesi üret -> çıktı dosyasına yaz.
    Etiket/kalite alanı eklemez; yalnızca 'ears' alanını ekler.
    UI beklenen sinyaller:
      - sinyal_log(str)
      - sinyal_ilerleme(int)
      - sinyal_bitti(str, bool)  # (mesaj_veya_yol, basarili)
      - sinyal_hata(str)
    """
    sinyal_log = Signal(str)
    sinyal_ilerleme = Signal(int)
    sinyal_bitti = Signal(str, bool)
    sinyal_hata = Signal(str)

    def __init__(self, girdi_dosya: str, cikti_dosya: str, talimatli: bool, parent=None):
        super().__init__(parent)
        self.girdi_dosya = girdi_dosya
        self.cikti_dosya = cikti_dosya
        self.talimatli = bool(talimatli)

    def _yeniden_yazici(self) -> YenidenYazici:
        ayar = EgitimAyar(
            temel_model=TEMEL_MODEL,
            cikti_klasoru=MODEL_CIKTI_KLASORU,
            maks_girdi_uz=MAKS_GIRDI_UZUNLUK,
            maks_hedef_uz=MAKS_HEDEF_UZUNLUK,
            izinli_sozluk=set(),
        )
        return YenidenYazici(ayar)

    def run(self) -> None:
        try:
            yy = self._yeniden_yazici()

            kayitlar = list(_oku_genel(self.girdi_dosya))
            n = max(1, len(kayitlar))
            self.sinyal_log.emit("[bilgi] Toplu yeniden yazım başlatılıyor…")
            self.sinyal_log.emit(f"Girdi kayıt sayısı: {len(kayitlar)}")

            ciktilar: List[Dict[str, Any]] = []
            for i, js in enumerate(kayitlar, start=1):
                metin = (js.get("cumle") or js.get("girdi") or "").strip()
                if metin:
                    ears = yy.yeniden_yaz(
                        metin,
                        num_beams=5,
                        kisitli=False,
                        emniyet=True,
                        tekrar_cezasi=1.05,
                    )
                    js["ears"] = ears

                ciktilar.append(js)

                if i % 10 == 0 or i == n:
                    p = int(i * 100 / n)
                    self.sinyal_ilerleme.emit(p)

            _yaz_genel(self.cikti_dosya, ciktilar)
            self.sinyal_log.emit(f"[✓] Yazım tamamlandı → {self.cikti_dosya}")
            self.sinyal_bitti.emit(self.cikti_dosya, True)

        except Exception:
            tb = traceback.format_exc()
            self.sinyal_log.emit("[HATA]\n" + tb)
            self.sinyal_hata.emit(tb)
            self.sinyal_bitti.emit("yazım hatası", False)


class EgitimIsci(QThread):
    sinyal_log = Signal(str)
    sinyal_ilerleme = Signal(int)
    sinyal_bitti = Signal(str, bool)
    sinyal_hata = Signal(str)

    def __init__(
        self,
        yol_train: str,
        yol_dev: str,
        cikti_klasor: str,
        *,
        lr: float = 2e-5,
        epoch: int = 6,
        batch: int = 1,
        lora_r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        parent=None,
    ):
        super().__init__(parent)
        self.yol_train = yol_train
        self.yol_dev = yol_dev
        self.cikti_klasor = cikti_klasor
        self.lr = float(lr)
        self.epoch = int(epoch)
        self.batch = int(batch)
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.lora_dropout = float(lora_dropout)

    def run(self):
        try:
            from betikler.egit_modul.ayar_kaynagi import (
                TEMEL_MODEL,
                MAKS_GIRDI_UZUNLUK,
                MAKS_HEDEF_UZUNLUK,
            )
            from betikler.egit_modul.tipler import EgitimAyar, EgitimParametreleri
            from betikler.egit_modul.egitim_yoneticisi import EgitimYoneticisi

            self.sinyal_log.emit("[bilgi] Eğitim başlatılıyor…")
            self.sinyal_log.emit(f"• train: {self.yol_train}")
            self.sinyal_log.emit(f"• dev:   {self.yol_dev or '(otomatik %10)'}")
            self.sinyal_log.emit(f"• çıktı: {self.cikti_klasor}")
            self.sinyal_log.emit(
                f"• lr={self.lr}  epoch={self.epoch}  batch={self.batch}  "
                f"lora_r={self.lora_r}  lora_alpha={self.lora_alpha}  lora_dropout={self.lora_dropout}"
            )

            ayar = EgitimAyar(
                temel_model=TEMEL_MODEL,
                cikti_klasoru=self.cikti_klasor,
                maks_girdi_uz=MAKS_GIRDI_UZUNLUK,
                maks_hedef_uz=MAKS_HEDEF_UZUNLUK,
                izinli_sozluk=set(),
            )
            prm = EgitimParametreleri(
                lrate=self.lr,
                epoch=self.epoch,
                batch=self.batch,
                lora_r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                kaydet_klasor=self.cikti_klasor,
                lora_hedef_profili="hafif",
            )

            cikti = EgitimYoneticisi(ayar).egit(
                yol_train=self.yol_train,
                yol_dev=(self.yol_dev or None),
                prm=prm,
            )
            self.sinyal_log.emit(f"[✓] Eğitim tamamlandı: {cikti}")
            self.sinyal_bitti.emit(cikti, True)

        except Exception as e:
            tb = traceback.format_exc()
            self.sinyal_log.emit("[HATA]\n" + tb)
            self.sinyal_hata.emit(str(e))
            self.sinyal_bitti.emit("egitim hatasi", False)
