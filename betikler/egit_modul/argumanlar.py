from typing import Optional
import torch

try:
    from transformers import Seq2SeqTrainingArguments as _TA
except Exception:
    from transformers import TrainingArguments as _TA


class ArgumanUretici:
    @staticmethod
    def olustur(
        cikti_klasoru: str,
        dev_var: bool,
        lrate: float,
        epoch: int,
        batch: int,
        max_steps: Optional[int],
    ) -> _TA:
        try:
            bf16_var = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        except Exception:
            bf16_var = False

        kwargs = dict(
            output_dir=cikti_klasoru,
            learning_rate=float(lrate),
            num_train_epochs=int(epoch),
            per_device_train_batch_size=int(batch),
            per_device_eval_batch_size=int(batch),
            max_steps=(int(max_steps) if max_steps is not None else None),
            logging_steps=10,
            logging_first_step=True,
            disable_tqdm=True,
            save_total_limit=2,
            report_to=[],
            optim="adamw_torch",
            lr_scheduler_type="linear",
            warmup_ratio=0.05,
            weight_decay=0.01,
            gradient_accumulation_steps=2,
            max_grad_norm=1.0,
            adam_beta1=0.9,
            adam_beta2=0.98,
            adam_epsilon=1e-8,
            fp16=False,
            bf16=bf16_var,
            remove_unused_columns=False,
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            dataloader_drop_last=False,
            save_safetensors=True,
        )

        if dev_var:
            kwargs.update(
                dict(
                    evaluation_strategy="epoch",
                    save_strategy="epoch",
                    load_best_model_at_end=True,
                    metric_for_best_model="eval_loss",
                    greater_is_better=False,
                    predict_with_generate=True,
                    generation_max_length=128,
                    generation_num_beams=4,
                )
            )
        else:
            kwargs.update(
                dict(
                    evaluation_strategy="no",
                    save_strategy="no",
                    predict_with_generate=False,
                )
            )

        kwargs["label_smoothing_factor"] = 0.0
        kwargs = {k: v for k, v in kwargs.items() if v is not None}

        try:
            return _TA(**kwargs)
        except TypeError:
            pass

        for k in [
            "evaluation_strategy",
            "save_strategy",
            "load_best_model_at_end",
            "metric_for_best_model",
            "greater_is_better",
            "predict_with_generate",
            "generation_max_length",
            "generation_num_beams",
            "warmup_ratio",
            "label_smoothing_factor",
            "gradient_accumulation_steps",
            "optim",
            "lr_scheduler_type",
            "bf16",
            "logging_first_step",
            "remove_unused_columns",
            "report_to",
            "save_safetensors",
            "dataloader_drop_last",
        ]:
            kwargs.pop(k, None)

        return _TA(**kwargs)
