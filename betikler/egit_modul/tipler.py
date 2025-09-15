from dataclasses import dataclass
from typing import Optional, Set


@dataclass
class EgitimAyar:
    temel_model: str
    cikti_klasoru: str
    maks_girdi_uz: int
    maks_hedef_uz: int
    izinli_sozluk: Set[str]


@dataclass
class EgitimParametreleri:
    lrate: float = 5e-5
    epoch: int = 3
    batch: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    kaydet_klasor: Optional[str] = None
    lora_hedef_profili: str = "guc"
    kullan_bf16: Optional[bool] = None
    kullan_fp16: Optional[bool] = None
