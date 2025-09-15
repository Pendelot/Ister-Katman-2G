from __future__ import annotations

import json
import os

from betikler.egit_modul import ayar_kaynagi as ak
from .yardimcilar import VAR_SAYILAN_ADAPTOR_DIZINI


class ModelDeposu:
    """
    Eğitim sonrası seçilen LoRA adaptör klasörünü:
      - anlık olarak betikler.egit_modul.ayar_kaynagi.MODEL_CIKTI_KLASORU değerine yazar,
      - diske kaydeder ki uygulama yeniden açıldığında hatırlansın.

    UI şu metodu çağırıyor:
        ModelDeposu.ayarlari_degistir(yeni_klasor)
    """

    KAYIT_DOSYASI = os.path.join("modeller", "son_adaptor.json")

    @staticmethod
    def _guvenli_klasor_yap(yol: str) -> str:
        p = os.path.abspath(yol or "")
        if not p:
            p = os.path.abspath(VAR_SAYILAN_ADAPTOR_DIZINI)
        os.makedirs(p, exist_ok=True)
        return p

    @staticmethod
    def ayarlari_degistir(yeni_adaptor_klasoru: str) -> str:
        """
        UI tarafından eğitim bittiğinde çağrılır.
        - ayar_kaynagi.MODEL_CIKTI_KLASORU değerini canlı olarak günceller,
        - diske yazar (persist),
        - güncel yolu geri döner.
        """
        p = ModelDeposu._guvenli_klasor_yap(yeni_adaptor_klasoru)

        ak.MODEL_CIKTI_KLASORU = p

        try:
            os.makedirs(os.path.dirname(ModelDeposu.KAYIT_DOSYASI), exist_ok=True)
            with open(ModelDeposu.KAYIT_DOSYASI, "w", encoding="utf-8") as f:
                json.dump({"adaptor": p}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

        return p

    @staticmethod
    def etkin_adaptor_klasoru() -> str:
        """Şu an etkin (runtime) adaptör klasörünü döndürür."""
        return getattr(ak, "MODEL_CIKTI_KLASORU", VAR_SAYILAN_ADAPTOR_DIZINI)

    @staticmethod
    def yukle_son_adaptor() -> str:
        """
        Uygulama başlarken çağırılabilir.
        Kaydedilmiş son adaptörü okur ve runtime ayarına yazar.
        """
        p = None
        try:
            if os.path.isfile(ModelDeposu.KAYIT_DOSYASI):
                with open(ModelDeposu.KAYIT_DOSYASI, "r", encoding="utf-8") as f:
                    js = json.load(f)
                    p = (js or {}).get("adaptor")
        except Exception:
            p = None

        if not p:
            p = VAR_SAYILAN_ADAPTOR_DIZINI

        p = ModelDeposu._guvenli_klasor_yap(p)
        ak.MODEL_CIKTI_KLASORU = p
        return p
