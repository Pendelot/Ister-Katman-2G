import json
import re
from typing import Callable, Dict, Iterable, List

from torch.utils.data import Dataset

_MIN_HEDEF_UZ = 5
_RGX_SPAM = re.compile(r"^[\s\.\,\:\;\-\(\)\/]+$")
_RGX_WS = re.compile(r"\s+")
_RGX_TRIM_PUNCT = re.compile(r"[ \t]+([,\.;:])")
_RGX_TOKEN = re.compile(r"[A-Za-z0-9%\.]+")


def _norm_str(s: str) -> str:
    s = (s or "").strip()
    s = _RGX_WS.sub(" ", s)
    s = s.rstrip(".")
    s = _RGX_TRIM_PUNCT.sub(r"\1", s)
    return s.lower()


def _tokens(s: str) -> List[str]:
    return _RGX_TOKEN.findall(s.lower())


def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    kes = len(sa & sb)
    bir = len(sa | sb)
    return kes / max(1, bir)


class CiftJsonl(Dataset):
    """
    JSONL satırları bekler. Esnek alan adları ve basit kalite filtreleri uygular.
    - Kayıt biçimi: {"girdi": str, "hedef": str} (ya da alternatif alan adları)
    - Filtreler:
        * min_hedef_uz: hedef en az bu uzunlukta olmalı
        * shall_zorunlu: hedef içinde 'shall' aranır (opsiyonel)
        * ayni_girdi_hedefi_at: normalize eşit (girdi==hedef) olanları at
        * benzerlik_esigi: Jaccard token benzerliği bu eşiği aşarsa at (kimlik benzeri)
        * yinelenen çiftleri atar
        * yalnızca noktalama/boşluk içeren hedefi atar
    - on_isle: metin önişleme/normalize kancası (None ise _norm_str)
    """

    VARSAYILAN_GIRDI_A = ("girdi", "input", "prompt", "src", "source", "text", "cumle")
    VARSAYILAN_HEDEF_A = ("hedef", "target", "output", "tgt", "label", "response", "ears")

    def __init__(
        self,
        yol: str,
        min_hedef_uz: int = _MIN_HEDEF_UZ,
        shall_zorunlu: bool = False,
        ayni_girdi_hedefi_at: bool = True,
        benzerlik_esigi: float = 0.92,
        girdi_alanlari: Iterable[str] = VARSAYILAN_GIRDI_A,
        hedef_alanlari: Iterable[str] = VARSAYILAN_HEDEF_A,
        on_isle: Callable[[str], str] | None = None,
        sessiz: bool = False,
    ):
        self.kayitlar: List[Dict[str, str]] = []
        self.istatistik: Dict[str, int] = {
            "ok": 0,
            "bos_satir": 0,
            "json_hata": 0,
            "alan_eksik": 0,
            "kisa_hedef": 0,
            "spam_hedef": 0,
            "shall_yok": 0,
            "ayni_girdi_hedef": 0,
            "cok_benzer": 0,
            "yinelenen": 0,
        }

        self.benzerlik_esigi = float(benzerlik_esigi)

        girdi_alanlari = tuple((a or "").strip().lower() for a in girdi_alanlari)
        hedef_alanlari = tuple((a or "").strip().lower() for a in hedef_alanlari)

        if on_isle is None:
            def on_isle(x: str) -> str:
                return _norm_str(x)

        seen_pairs = set()

        with open(yol, "r", encoding="utf-8") as f:
            for satir_no, satir in enumerate(f, start=1):
                s = satir.strip("\ufeff").strip()
                if not s:
                    self.istatistik["bos_satir"] += 1
                    continue

                try:
                    js = json.loads(s)
                except Exception:
                    self.istatistik["json_hata"] += 1
                    continue

                jsl = {}
                for k, v in js.items():
                    kk = (k or "").strip().lower()
                    vv = v if isinstance(v, str) else ("" if v is None else str(v))
                    jsl[kk] = vv

                g = next((jsl[k] for k in girdi_alanlari if k in jsl and jsl[k].strip()), None)
                h = next((jsl[k] for k in hedef_alanlari if k in jsl and jsl[k].strip()), None)
                if not (g and h):
                    self.istatistik["alan_eksik"] += 1
                    continue

                g2 = on_isle(g)
                h2 = on_isle(h)

                if len(h2) < min_hedef_uz:
                    self.istatistik["kisa_hedef"] += 1
                    continue
                if _RGX_SPAM.match(h2):
                    self.istatistik["spam_hedef"] += 1
                    continue

                if shall_zorunlu:
                    hl = " " + h2.lower() + " "
                    if " shall " not in hl:
                        self.istatistik["shall_yok"] += 1
                        continue

                if ayni_girdi_hedefi_at and (g2 == h2):
                    self.istatistik["ayni_girdi_hedef"] += 1
                    continue

                if self.benzerlik_esigi > 0.0:
                    jac = _jaccard(_tokens(g2), _tokens(h2))
                    if jac >= self.benzerlik_esigi:
                        self.istatistik["cok_benzer"] += 1
                        continue

                key = (g2, h2)
                if key in seen_pairs:
                    self.istatistik["yinelenen"] += 1
                    continue
                seen_pairs.add(key)

                self.kayitlar.append({"girdi": g2, "hedef": h2})
                self.istatistik["ok"] += 1

        if not self.kayitlar:
            raise ValueError(f"Boş/bozuk veri: {yol}")

        if not sessiz:
            toplam = sum(self.istatistik.values())
            atilan = toplam - self.istatistik["ok"]
            print(
                f"[bilgi] {yol}: {self.istatistik['ok']} örnek alındı, "
                f"{atilan} satır atlandı "
                f"(bos={self.istatistik['bos_satir']}, json={self.istatistik['json_hata']}, "
                f"alan={self.istatistik['alan_eksik']}, kisa={self.istatistik['kisa_hedef']}, "
                f"spam={self.istatistik['spam_hedef']}, shall={self.istatistik['shall_yok']}, "
                f"ayni={self.istatistik['ayni_girdi_hedef']}, benzer={self.istatistik['cok_benzer']}, "
                f"yine={self.istatistik['yinelenen']})"
            )

    def __len__(self) -> int:
        return len(self.kayitlar)

    def __getitem__(self, i: int) -> Dict[str, str]:
        return self.kayitlar[i]


from .model_ve_derleyici import _normalle as __norm


class MetinAraclari:
    @staticmethod
    def normalle(m: str) -> str:
        return __norm(_norm_str(m))
