from dataclasses import dataclass
from typing import Any, Dict, List
import re
import torch


_RGX_WS = re.compile(r"[ \t]+")


def _normalle(m: str) -> str:
    if not isinstance(m, str):
        m = "" if m is None else str(m)
    m = (
        m.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
    )
    m = _RGX_WS.sub(" ", m).replace("\r\n", "\n").replace("\r", "\n")
    return m.strip()


@dataclass
class Derleyici:
    tok: Any
    maks_girdi_uz: int
    maks_hedef_uz: int

    def __call__(self, örnekler: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        gir = [e.get("girdi", "") for e in örnekler]
        hef = [e.get("hedef", "") for e in örnekler]

        enc = self.tok(
            gir,
            max_length=int(self.maks_girdi_uz),
            truncation=True,
            padding="longest",
            return_tensors="pt",
        )
        dec = self.tok(
            text_target=hef,
            max_length=int(self.maks_hedef_uz),
            truncation=True,
            padding="longest",
            return_tensors="pt",
        )

        labels = dec["input_ids"]
        pad_id = self.tok.pad_token_id
        if pad_id is not None:
            labels = labels.clone()
            labels[labels == pad_id] = -100

        görünen_token = int((labels != -100).sum().item())
        if görünen_token == 0:
            raise ValueError(
                "Derleyici: labels tamamen -100 oldu. "
                "Muhtemel nedenler: hedef metin çok kısa/boş, "
                "maks_hedef_uz çok küçük, ya da tokenize sonrası her şey PAD."
            )

        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }


class T5LoraModelKurucu:
    @staticmethod
    def kur(temel_model: str, lora_r: int, lora_alpha: int, lora_dropout: float, profil: str = "guc"):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except Exception as e:
            raise RuntimeError("peft yüklü değil, LoRA kurulamadı") from e

        tok = AutoTokenizer.from_pretrained(temel_model, use_fast=True)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(temel_model)

        if profil == "hafif":
            hedef_moduller = ["q", "v"]
        else:
            hedef_moduller = ["q", "k", "v", "o"]

        lc = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=hedef_moduller,
            bias="none",
        )
        mdl = get_peft_model(mdl, lc)
        mdl.print_trainable_parameters()
        return tok, mdl
