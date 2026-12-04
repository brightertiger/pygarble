"""LightningModule around AutoModelForSequenceClassification (2 labels,
0 clean, 1 gibberish), AdamW with the transformers linear warm-up schedule,
and optional distillation from a frozen teacher (KL on the soft labels,
mixed with cross-entropy). `layers` keeps only the encoder's first N layers
(a truncated student initialised from the model's own weights). Teacher and
student share the tokenizer, so the teacher runs on the same input_ids."""

import lightning as L
import torch
import torch.nn.functional as F
from torchmetrics import MeanMetric
from torchmetrics.classification import (
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
    BinarySpecificity,
)
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

LABELS = ("clean", "gibberish")
KEYS = ("input_ids", "attention_mask")


def classifier_config(model, layers=None, pad_id=1):
    cfg = AutoConfig.from_pretrained(
        model,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={v: i for i, v in enumerate(LABELS)},
        pad_token_id=pad_id,
    )
    if layers:
        cfg.num_hidden_layers = layers
    return cfg


class Classifier(L.LightningModule):
    def __init__(
        self,
        model,
        lr=1e-4,
        weight_decay=0.01,
        warmup_steps=1000,
        total_steps=10_000,
        teacher=None,
        alpha=0.5,
        temperature=2.0,
        layers=None,
        pad_id=1,
    ):
        super().__init__()
        self.save_hyperparameters()
        # dtype=float32: transformers 5 otherwise keeps the checkpoint dtype
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model,
            config=classifier_config(model, layers, pad_id),
            ignore_mismatched_sizes=True,
            dtype=torch.float32,
        )
        self.model.train()  # from_pretrained returns it in eval mode
        self.teacher = None
        if teacher:
            self.teacher = AutoModelForSequenceClassification.from_pretrained(
                teacher, dtype=torch.float32
            ).eval()
            self.teacher.requires_grad_(False)
        self.strict_loading = False  # checkpoints leave the teacher out
        self.val_loss = MeanMetric()
        self.val_f1 = BinaryF1Score()
        self.val_p = BinaryPrecision()
        self.val_r = BinaryRecall()
        self.val_spec = BinarySpecificity()

    def forward(self, batch):
        return self.model(**{k: batch[k] for k in KEYS}).logits

    def training_step(self, batch, _):
        logits, y = self(batch), batch["labels"]
        ce = F.cross_entropy(logits.float(), y)
        loss = ce
        if self.teacher is not None:
            with torch.no_grad():
                t = self.teacher(**{k: batch[k] for k in KEYS}).logits
            T = self.hparams.temperature
            kl = (
                F.kl_div(
                    F.log_softmax(logits.float() / T, -1),
                    F.log_softmax(t.float() / T, -1),
                    log_target=True,
                    reduction="batchmean",
                )
                * T
                * T
            )
            loss = self.hparams.alpha * kl + (1 - self.hparams.alpha) * ce
            self.log("train_kl", kl)
        acc = (logits.argmax(-1) == y).float().mean()
        self.log_dict({"train_loss": loss, "train_ce": ce, "train_acc": acc})
        return loss

    def validation_step(self, batch, _):
        logits, y = self(batch), batch["labels"]
        loss = F.cross_entropy(logits.float(), y, reduction="none")
        pred = logits.argmax(-1)
        self.val_loss.update(loss)
        for m in (self.val_f1, self.val_p, self.val_r, self.val_spec):
            m.update(pred, y)

    def on_validation_epoch_end(self):
        self.log_dict(
            {
                "val_loss": self.val_loss.compute(),
                "val_f1": self.val_f1.compute(),
                "val_precision": self.val_p.compute(),
                "val_recall": self.val_r.compute(),
                "val_fpr": 1.0 - self.val_spec.compute(),
            }
        )
        for m in (
            self.val_loss,
            self.val_f1,
            self.val_p,
            self.val_r,
            self.val_spec,
        ):
            m.reset()

    def train(self, mode=True):  # the teacher stays in eval mode
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    def on_save_checkpoint(self, ckpt):
        ckpt["state_dict"] = {
            k: v
            for k, v in ckpt["state_dict"].items()
            if not k.startswith("teacher.")
        }

    def configure_optimizers(self):
        params = list(self.model.named_parameters())
        opt = torch.optim.AdamW(
            [
                {
                    "params": [p for _, p in params if p.ndim > 1],
                    "weight_decay": self.hparams.weight_decay,
                },
                {
                    "params": [p for _, p in params if p.ndim <= 1],
                    "weight_decay": 0.0,
                },
            ],
            lr=self.hparams.lr,
        )
        sch = get_linear_schedule_with_warmup(
            opt, self.hparams.warmup_steps, self.hparams.total_steps
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sch, "interval": "step"},
        }
