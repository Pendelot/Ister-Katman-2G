import json
import os
import re
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, LogitsProcessorList, PreTrainedModel

from .ayar_kaynagi import CIHAZ
from .tipler import EgitimAyar

_RGX_WS = re.compile(r"[ \t]+")
_PAREN = re.compile(r"\s*\([^)]*\)")
_RGX_BAS = re.compile(r"^\s*(when|if|while|where)\b", re.I)


def _normalize(m: str) -> str:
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


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _fiil3(ing: str) -> str:
    v = (ing or "").lower()
    if not v:
        return v
    if v.endswith("s"):
        return v
    if v.endswith(("ch", "sh", "x", "o")):
        return v + "es"
    if v.endswith("y") and len(v) > 1 and v[-2] not in "aeiou":
        return v[:-1] + "ies"
    return v + "s"


def _temizle(s: str) -> str:
    s = (s or "").strip().strip('"').strip("'")
    s = s.replace("..", ".").replace(" ,", ",")
    s = re.sub(r"\s{2,}", " ", s)
    return s


def ears_kurala_gore(orijinal: str) -> Optional[str]:
    if not orijinal:
        return None
    o = (orijinal or "").strip()

    m = re.match(r"^\s*To\s+(.+?),\s*(?:the\s+)?(.+?)\s+([a-zA-Z]+)\s+(.+?)\.?\s*$", o, flags=re.I)
    if m:
        hedef = m.group(1).strip().rstrip(".")
        aktor = re.sub(r"^\s*the\s+", "", m.group(2).strip(), flags=re.I)
        fiil = m.group(3).strip().lower()
        nesne = m.group(4).strip().rstrip(".")
        return f"When the {aktor} {_fiil3(fiil)} {nesne}, then the system shall {hedef}."

    m = re.match(r"^\s*An alarm is expected when (.+)$", o, flags=re.I)
    if m:
        kosul = m.group(1).strip().rstrip(".")
        return f"When {kosul}, then the system shall raise an alarm."

    m = re.match(r"^\s*At the end of each shift,\s*(.+?)\.\s*$", o, flags=re.I)
    if m:
        kalan = m.group(1).strip()
        kalan = re.sub(r"^(?:the\s+)?maintenance\s+staff\s+", "", kalan, flags=re.I)
        kalan = re.sub(r"^(?:will|shall)\s+", "", kalan, flags=re.I)
        return f"At the end of each shift, the system shall {kalan}."

    m = re.match(r"^\s*Before enabling\s+([^,\.]+),\s*(.+?)\s+is verified.*$", o, flags=re.I)
    if m:
        x = m.group(1).strip()
        y = m.group(2).strip()
        return f"When {y} is verified, then the system shall enable {x}."

    m = re.match(r"^\s*For audit purposes,?\s*([^,\.]+)\s+are kept\s+(.+?)\.?\s*$", o, flags=re.I)
    if m:
        nesne = m.group(1).strip()
        sure = m.group(2).strip()
        return f"The system shall retain {nesne} for at least {sure}."

    m = re.match(r"^\s*If\s+(.+?),\s*(.+?)\s+is not permitted\.?\s*$", o, flags=re.I)
    if m:
        kosul = m.group(1).strip()
        y = re.sub(r"^normal\s+", "", m.group(2).strip(), flags=re.I)
        return f"When {kosul}, then the system shall inhibit {y}."

    m = re.match(r"^\s*Periodic\s+(.+?)\s+are executed every\s+(.+?)\s+to\s+(.+?)\.?\s*$", o, flags=re.I)
    if m:
        ne = m.group(1).strip()
        per = m.group(2).strip()
        ama = m.group(3).strip()
        return f"Every {per}, the system shall execute {ne} to {ama}."

    return None


def ears_emniyet_duzelt(cikti: str, orijinal: str) -> str:
    o = _temizle(orijinal)
    s = _temizle(cikti)
    if not s:
        return s

    if re.search(
        r"(?:<|>|\bevent[-\s]?driven\b|\bstate[-\s]?driven\b|\bpre/?post[-\s]?condition\b|\bubiquitous\b|\bperiodic\b|\bcondition\b|\bresponse\b)",
        s,
        flags=re.I,
    ):
        kural = ears_kurala_gore(o)
        if kural:
            s = kural

    s = re.sub(r"\b(will|should)\b", "shall", s, flags=re.I)
    s = re.sub(r"\bpermissiblty\b", "permissible", s, flags=re.I)
    s = re.sub(r"\b(and and|or or)\b", "and", s, flags=re.I)
    s = s.replace("then then", "then")
    s = re.sub(r"\bshall\s+shall\b", "shall", s, flags=re.I)
    s = re.sub(r"\bto be audited by auditors\b", "", s, flags=re.I)

    s = _PAREN.sub("", s).strip()
    s = re.sub(r"\s{2,}", " ", s)

    s = re.sub(r"^If\s*,\s*then\s*", "If ", s, flags=re.I)

    goto_clean = False

    m = re.match(r"^To\s+(.+?),\s*(?:the\s+)?(.+?)\s+([a-z]+)\s+(.+?)\.?$", s, flags=re.I)
    if m:
        hedef = m.group(1).strip()
        aktor = re.sub(r"^\s*the\s+", "", m.group(2).strip(), flags=re.I)
        fiil3 = _fiil3(m.group(3))
        nesne = m.group(4).strip().rstrip(".")
        s = f"When the {aktor} {fiil3} {nesne}, then the system shall {hedef}."
        goto_clean = True

    if not goto_clean:
        m = re.match(r"^An alarm is expected when (.+)$", s, flags=re.I)
        if m:
            kosul = m.group(1).rstrip(".")
            s = f"When {kosul}, then the system shall raise an alarm."
            goto_clean = True

    if not goto_clean:
        m = re.match(r"^Before enabling ([^,\.]+),\s*(.+?)\s+is verified.*$", s, flags=re.I)
        if m:
            x = m.group(1).strip()
            y = m.group(2).strip()
            s = f"When {y} is verified, then the system shall enable {x}."
            goto_clean = True

    if not goto_clean:
        m = re.match(r"^At the end of each shift,\s*(.+?)\.$", s, flags=re.I)
        if m:
            kalip = m.group(1).strip()
            kalip = re.sub(r"^(?:the\s+)?maintenance\s+staff\s+", "", kalip, flags=re.I)
            kalip = re.sub(r"^(?:will|shall)\s+", "", kalip, flags=re.I)
            s = f"At the end of each shift, the system shall {kalip}."
            goto_clean = True

    if not goto_clean:
        m = re.match(r"^For audit purposes,?\s*([^,\.]+)\s+are kept\s+(.+?)\.?$", s, flags=re.I)
        if m:
            nesne = m.group(1).strip()
            sure = m.group(2).strip()
            s = f"The system shall retain {nesne} for at least {sure}."
            goto_clean = True

    if not goto_clean:
        m = re.match(r"^Periodic\s+(.+?)\s+are executed every\s+(.+?)\s+to\s+(.+?)\.?$", s, flags=re.I)
        if m:
            ne = m.group(1).strip()
            per = m.group(2).strip()
            ama = m.group(3).strip()
            s = f"Every {per}, the system shall execute {ne} to {ama}."
            goto_clean = True

    if not goto_clean:
        m = re.match(r"^(If|When)\s+(.+?),\s*(.+?)\s+is not permitted\.?$", s, flags=re.I)
        if m:
            kosul = m.group(2).strip()
            y = re.sub(r"^normal\s+", "", m.group(3).strip(), flags=re.I)
            s = f"When {kosul}, then the system shall inhibit {y}."
            goto_clean = True

    if not re.match(r"^(When|If|While|Before|After|Every|At the end of)\b", s, flags=re.I):
        if not s.lower().startswith("the system shall"):
            s = "The system shall " + s[0].lower() + s[1:] if s else "The system shall ..."

    s = re.sub(r"\bthen\s+the\s+system\s+shall\s+shall\b", "then the system shall", s, flags=re.I)
    s = re.sub(r"\bdetect\b.*\bdetect\b", "detect", s, flags=re.I)
    s = re.sub(r"\s{2,}", " ", s).strip()
    s = _cap(s)
    if not s.endswith("."):
        s += "."
    s = re.sub(r"(\d)([A-Za-z°%])", r"\1 \2", s)

    s = re.sub(r"\b(\w+)\s+\1\b", r"\1", s, flags=re.I)
    s = re.sub(r"\bfor at least\b(?:\s+for at least\b)+", "for at least", s)
    s = re.sub(r"\s+in a (?:computer )?system(?:\s+system)?\.?$", ".", s, flags=re.I)
    s = s.replace("configuratioed", "configured")

    m2 = re.match(r"^If\s+(.+?),\s*.*\bnot\s+(?:permitted|permissible)\b.*$", s, flags=re.I)
    if m2:
        kosul = m2.group(1).strip()
        s = f"When {kosul}, then the system shall inhibit start."

    if re.match(r"^If\b", s, flags=re.I) and "then the system shall" in s.lower():
        s = re.sub(r"^If\b", "When", s, flags=re.I)

    s = s.strip()
    if s and not s.endswith("."):
        s += "."
    return s


class YenidenYazici:
    def __init__(self, ayar: EgitimAyar):
        self.ayar = ayar
        self.tok = AutoTokenizer.from_pretrained(self.ayar.temel_model, use_fast=True)
        if self.tok.pad_token_id is None and self.tok.eos_token_id is not None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model: Optional[PreTrainedModel] = None
        self.talimat = (
            "Rewrite the input as a single, concise and verifiable requirement sentence using SHALL. "
            "Do not mention any template or category names. Output only the requirement sentence."
        )

    def yukle(self, adaptor_klasoru: Optional[str] = None) -> None:
        torch_dtype = torch.float16 if torch.cuda.is_available() else None
        mdl: PreTrainedModel = AutoModelForSeq2SeqLM.from_pretrained(
            self.ayar.temel_model, torch_dtype=torch_dtype
        ).to(CIHAZ)
        if getattr(mdl.config, "decoder_start_token_id", None) is None:
            mdl.config.decoder_start_token_id = self.tok.pad_token_id
        if adaptor_klasoru and os.path.isdir(adaptor_klasoru):
            peft = PeftModel.from_pretrained(mdl, adaptor_klasoru)
            try:
                mdl = peft.merge_and_unload()
            except Exception:
                mdl = peft
        self.model = mdl.eval()

    @torch.inference_mode()
    def yeniden_yaz(
        self,
        kaynak_metin: str,
        max_uzunluk: Optional[int] = None,
        num_beams: int = 5,
        kisitli: bool = False,
        emniyet: bool = True,
        tekrar_cezasi: Optional[float] = None,
    ) -> str:
        kural_cikti = ears_kurala_gore(kaynak_metin or "")
        if kural_cikti:
            return ears_emniyet_duzelt(kural_cikti, kaynak_metin) if emniyet else kural_cikti

        if self.model is None:
            self.yukle(adaptor_klasoru=self.ayar.cikti_klasoru)

        temiz_girdi = _normalize(kaynak_metin) or ""
        metin = self.talimat + "\n" + temiz_girdi

        girdi = self.tok(
            [metin],
            max_length=int(self.ayar.maks_girdi_uz),
            truncation=True,
            return_tensors="pt",
        ).to(self.model.device)

        hedef_cap = int(max_uzunluk or self.ayar.maks_hedef_uz)
        max_new = max(8, min(64, hedef_cap))
        min_new = max(8, min(24, max_new // 2))

        gen_kwargs = dict(
            max_new_tokens=max_new,
            min_new_tokens=min_new,
            num_beams=int(num_beams),
            repetition_penalty=float(tekrar_cezasi) if tekrar_cezasi is not None else 1.05,
            do_sample=False,
            use_cache=True,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
            eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.pad_token_id,
        )

        try:
            if kisitli and getattr(self.ayar, "izinli_sozluk", None):
                from .izinli_ve_logits import CiktiKisitlayici, IzinliTokenUretici

                izinli = IzinliTokenUretici(self.tok, self.ayar.izinli_sozluk).kume(metin)
                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [
                        CiktiKisitlayici(
                            izinli,
                            self.tok.eos_token_id,
                            self.tok.pad_token_id,
                            getattr(self.tok, "bos_token_id", None),
                        )
                    ]
                )
        except Exception:
            pass

        out = self.model.generate(**girdi, **gen_kwargs)
        sonuc = self.tok.decode(out[0], skip_special_tokens=True).strip()

        if re.search(
            r"(?:<|>|\bevent[-\s]?driven\b|\bstate[-\s]?driven\b|\bpre/?post[-\s]?condition\b|\bubiquitous\b|\bperiodic\b|\bcondition\b|\bresponse\b)",
            sonuc,
            flags=re.I,
        ):
            kural_cikti = ears_kurala_gore(kaynak_metin or "")
            if kural_cikti:
                sonuc = kural_cikti

        if len(sonuc) < 4:
            gen_kwargs.update(dict(do_sample=True, temperature=0.9, top_p=0.95))
            out = self.model.generate(**girdi, **gen_kwargs)
            sonuc = self.tok.decode(out[0], skip_special_tokens=True).strip()

        if emniyet:
            sonuc = ears_emniyet_duzelt(sonuc, kaynak_metin)

        return sonuc

    @torch.inference_mode()
    def toplu_yeniden_yaz(
        self,
        giris_jsonl: str,
        cikis_jsonl: str,
        alan_girdi: str = "girdi",
        alan_tahmin: str = "hedef_tahmin",
        max_uzunluk: Optional[int] = None,
        num_beams: int = 5,
        kisitli: bool = False,
        emniyet: bool = True,
    ) -> None:
        if self.model is None:
            self.yukle(adaptor_klasoru=self.ayar.cikti_klasoru)

        with open(giris_jsonl, "r", encoding="utf-8") as fin, open(cikis_jsonl, "w", encoding="utf-8") as fout:
            for satir in fin:
                s = satir.strip()
                if not s:
                    continue
                try:
                    js = json.loads(s)
                except Exception:
                    continue

                k = js.get(alan_girdi, "") or js.get("cumle", "")
                if not k:
                    continue

                tahmin = self.yeniden_yaz(
                    k,
                    max_uzunluk=max_uzunluk,
                    num_beams=num_beams,
                    kisitli=kisitli,
                    emniyet=emniyet,
                )

                js[alan_tahmin] = tahmin
                js["ears"] = tahmin
                fout.write(json.dumps(js, ensure_ascii=False) + "\n")
