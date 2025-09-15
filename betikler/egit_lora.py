from __future__ import annotations
from typing import Optional, Iterable, Dict, Any, Set

from .egit_modul.ayar_kaynagi import (
    TEMEL_MODEL,
    MODEL_CIKTI_KLASORU,
    MAKS_GIRDI_UZUNLUK,
    MAKS_HEDEF_UZUNLUK,
    IZINLI_SOZLUK,
)
from .egit_modul.tipler import EgitimAyar, EgitimParametreleri
from .egit_modul.egitim_yoneticisi import EgitimYoneticisi


def egit(
    yol_train: str,
    yol_dev: Optional[str] = None,
    cikti_klasor: Optional[str] = None,
    lrate: float = 3e-5,
    epoch: int = 5,
    batch: int = 8,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    shall_zorunlu: bool = True,
    ayni_girdi_hedefi_at: bool = True,
    benzerlik_esigi: float = 0.92,
    sessiz: bool = False,
    ek_izinli_ifadeler: Optional[Iterable[str]] = None,
    **_fazladan: Dict[str, Any],
) -> str:
    sozluk: Set[str] = set(IZINLI_SOZLUK)
    if ek_izinli_ifadeler:
        sozluk |= set(ek_izinli_ifadeler)

    ayar = EgitimAyar(
        temel_model=TEMEL_MODEL,
        cikti_klasoru=(cikti_klasor or MODEL_CIKTI_KLASORU),
        maks_girdi_uz=MAKS_GIRDI_UZUNLUK,
        maks_hedef_uz=MAKS_HEDEF_UZUNLUK,
        izinli_sozluk=sozluk,
    )

    prm = EgitimParametreleri(
        lrate=lrate,
        epoch=epoch,
        batch=batch,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        kaydet_klasor=(cikti_klasor or MODEL_CIKTI_KLASORU),
    )

    dataset_secenekleri = dict(
        shall_zorunlu=shall_zorunlu,
        ayni_girdi_hedefi_at=ayni_girdi_hedefi_at,
        benzerlik_esigi=benzerlik_esigi,
        sessiz=sessiz,
    )

    return EgitimYoneticisi(ayar).egit(
        yol_train=yol_train,
        yol_dev=yol_dev,
        prm=prm,
        **dataset_secenekleri,
        **_fazladan,
    )


__all__ = ["egit"]
