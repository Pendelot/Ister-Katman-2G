from typing import List, Optional, Set

import torch
from transformers import AutoTokenizer, LogitsProcessor


class IzinliTokenUretici:
    def __init__(self, tokenleyici: AutoTokenizer, sozluk: Set[str]):
        self.tok = tokenleyici
        self.sozluk = set(sozluk)

    def _toks(self, s: str) -> List[int]:
        return self.tok([s], add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()

    def kume(self, kaynak_metin: str) -> Set[int]:
        izinli = set(self._toks(kaynak_metin))
        for s in self.sozluk:
            izinli.update(self._toks(s))
        return izinli


class CiktiKisitlayici(LogitsProcessor):
    def __init__(
        self,
        allowed_id_kumesi: Set[int],
        eos_id: Optional[int],
        pad_id: Optional[int],
        bos_id: Optional[int],
    ):
        super().__init__()
        self.allowed = set(allowed_id_kumesi)
        for t in (eos_id, pad_id, bos_id):
            if t is not None:
                self.allowed.add(t)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        yasak_mask = torch.ones_like(scores, dtype=torch.bool)
        if self.allowed:
            idx = torch.tensor(list(self.allowed), device=scores.device)
            yasak_mask.index_fill_(1, idx, False)
        scores[yasak_mask] = float("-inf")
        return scores
