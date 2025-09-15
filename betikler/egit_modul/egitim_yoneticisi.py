import math
import re

from torch.utils.data import Subset, random_split
from transformers import EarlyStoppingCallback, Trainer, set_seed

from .argumanlar import ArgumanUretici
from .model_ve_derleyici import Derleyici, T5LoraModelKurucu
from .tipler import EgitimAyar, EgitimParametreleri
from .veri import CiftJsonl

try:
    from .metrikler import compute_kalite  # compute_kalite(tokenizer) -> callable
except Exception:
    compute_kalite = None


def _kimlik_orani(ds) -> float:
    """Veri kümesinde girdi==hedef kimlik oranını kaba şekilde hesapla."""
    def _norm(s: str) -> str:
        s = (s or "").strip().lower()
        s = re.sub(r"\s+", " ", s).rstrip(".")
        return s

    toplam = len(ds)
    if toplam == 0:
        return 0.0

    ayni = 0
    if hasattr(ds, "kayitlar"):
        for k in ds.kayitlar:
            g = _norm(k.get("girdi", ""))
            h = _norm(k.get("hedef", ""))
            if g == h:
                ayni += 1
    else:
        for i in range(len(ds)):
            k = ds[i]
            g = _norm(k.get("girdi", ""))
            h = _norm(k.get("hedef", ""))
            if g == h:
                ayni += 1
    return ayni / max(1, toplam)


class EgitimYoneticisi:
    def __init__(self, ayar: EgitimAyar):
        self.ayar = ayar

    def egit(
        self,
        yol_train: str,
        yol_dev: str | None,
        prm: EgitimParametreleri,
        **secenekler,
    ) -> str:
        """
        secenekler:
          - shall_zorunlu: bool = True
          - ayni_girdi_hedefi_at: bool = True
          - benzerlik_esigi: float = 0.92
          - sessiz: bool = False
          - debug_mini_overfit: bool = False
        """
        set_seed(42)

        shall_zorunlu = bool(secenekler.get("shall_zorunlu", True))
        ayni_girdi_hedefi_at = bool(secenekler.get("ayni_girdi_hedefi_at", True))
        benzerlik_esigi = float(secenekler.get("benzerlik_esigi", 0.92))
        sessiz = bool(secenekler.get("sessiz", False))
        debug_mini_overfit = bool(secenekler.get("debug_mini_overfit", False))

        print(
            f"[teşhis] veri filtresi: shall={shall_zorunlu}  ayni_at={ayni_girdi_hedefi_at}  "
            f"benzerlik_eşiği={benzerlik_esigi:.2f}"
        )

        tum_train = CiftJsonl(
            yol_train,
            shall_zorunlu=shall_zorunlu,
            ayni_girdi_hedefi_at=ayni_girdi_hedefi_at,
            benzerlik_esigi=benzerlik_esigi,
            sessiz=sessiz,
        )

        if yol_dev:
            train_ds = tum_train
            dev_ds = CiftJsonl(
                yol_dev,
                shall_zorunlu=shall_zorunlu,
                ayni_girdi_hedefi_at=ayni_girdi_hedefi_at,
                benzerlik_esigi=benzerlik_esigi,
                sessiz=sessiz,
            )
        else:
            n = len(tum_train)
            n_dev = max(1, int(0.10 * n))
            n_train = max(1, n - n_dev)
            train_ds, dev_ds = random_split(tum_train, [n_train, n_dev], generator=None)

        try:
            print(f"[teşhis] train kimlik oranı: { _kimlik_orani(train_ds):.3f}")
            if dev_ds:
                print(f"[teşhis] dev   kimlik oranı: { _kimlik_orani(dev_ds):.3f}")
        except Exception as _e:
            print(f"[teşhis] kimlik oranı hesaplanamadı: {_e}")

        if debug_mini_overfit:
            print("[teşhis] MINI-OVERFIT modu: veri 20 örneğe indiriliyor, epoch=30, lr=1e-4")
            ilk_n = 20
            train_ds = Subset(train_ds, list(range(min(ilk_n, len(train_ds)))))
            if dev_ds:
                dev_ds = Subset(dev_ds, list(range(min(ilk_n, len(dev_ds)))))
            try:
                prm.epoch = 30
                prm.lrate = 1e-4
            except Exception:
                pass

        tok, mdl = T5LoraModelKurucu.kur(
            self.ayar.temel_model,
            prm.lora_r,
            prm.lora_alpha,
            prm.lora_dropout,
            profil=getattr(prm, "lora_hedef_profili", "guc"),
        )
        derleyici = Derleyici(tok, self.ayar.maks_girdi_uz, self.ayar.maks_hedef_uz)

        n_train = len(train_ds)
        adim_per_epoch = math.ceil(n_train / max(1, prm.batch))
        max_adim = adim_per_epoch * max(1, prm.epoch)

        cikti = prm.kaydet_klasor or self.ayar.cikti_klasoru
        args = ArgumanUretici.olustur(
            cikti_klasoru=cikti,
            dev_var=bool(dev_ds),
            lrate=prm.lrate,
            epoch=prm.epoch,
            batch=prm.batch,
            max_steps=max_adim,
        )

        kullan_bf16 = getattr(prm, "kullan_bf16", None)
        kullan_fp16 = getattr(prm, "kullan_fp16", None)
        if hasattr(args, "bf16") and kullan_bf16 is not None:
            args.bf16 = bool(kullan_bf16)
        if hasattr(args, "fp16") and kullan_fp16 is not None:
            args.fp16 = bool(kullan_fp16)

        trainer_kwargs = {
            "model": mdl,
            "args": args,
            "train_dataset": train_ds,
            "eval_dataset": (dev_ds if dev_ds else None),
            "data_collator": derleyici,
        }

        try:
            egitici = Trainer(**trainer_kwargs, processing_class=tok)
        except TypeError:
            egitici = Trainer(**trainer_kwargs, tokenizer=tok)

        try:
            from transformers.trainer_utils import IntervalStrategy
        except Exception:
            IntervalStrategy = None

        def _eval_aktif_mi(_args) -> bool:
            try:
                if IntervalStrategy is not None and hasattr(_args, "eval_strategy"):
                    return _args.eval_strategy != IntervalStrategy.NO
            except Exception:
                pass
            strat = getattr(_args, "evaluation_strategy", None)
            if isinstance(strat, str):
                return strat.lower() in ("steps", "epoch")
            return False

        if dev_ds and _eval_aktif_mi(args):
            try:
                if hasattr(args, "load_best_model_at_end"):
                    args.load_best_model_at_end = True
                if hasattr(args, "metric_for_best_model") and not getattr(args, "metric_for_best_model", None):
                    args.metric_for_best_model = "eval_loss"
                if hasattr(args, "greater_is_better") and getattr(args, "greater_is_better", None) is None:
                    args.greater_is_better = False
            except Exception:
                pass
            egitici.add_callback(EarlyStoppingCallback(early_stopping_patience=2))

        egitici.train()
        egitici.save_model(cikti)
        return cikti
