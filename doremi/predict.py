"""Batched prediction used by the scorer and by the construction pipeline.

Precision. The tables of the paper were computed on CUDA with bfloat16 autocast; this is the default on a GPU and
reproduces them exactly. On a CPU (or with DOREMI_AMP=0) the same code runs in float32: predictions then differ on a
handful of borderline rows (a few tenths of a point at most, see docs/reproducing.md). Cached faulty / clean scores are
kept per precision, so the two never mix.
"""
from __future__ import annotations
import os
import numpy as np, torch
from . import data as D, paths

DEV = os.environ.get("DOREMI_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
_AMP = DEV.startswith("cuda") and os.environ.get("DOREMI_AMP", "1") != "0"


def precision() -> str:
    return "bf16" if (_AMP and DEV.startswith("cuda")) else "fp32"


@torch.no_grad()
def predict_dense(model, x, bs=1024, proba=False):
    """Image / tabular models. `model` must already be on DEV."""
    model.eval(); out = []; x = torch.as_tensor(x)
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision() == "bf16"):
            lg = model(xb).float()
        out.append(lg.softmax(1).cpu() if proba else lg.argmax(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, int)


def tokenize(tok, texts, L):
    enc = tok(texts, truncation=True, max_length=L, padding="max_length", return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


@torch.no_grad()
def predict_txt(hf_model, tok, texts, L, bs=256, proba=False):
    """Text models: `hf_model` is the Hugging Face classifier (the `.m` of the TxtNet wrapper), already on DEV."""
    hf_model.eval(); out = []
    for i in range(0, len(texts), bs):
        ids, am = tokenize(tok, texts[i:i + bs], L)
        m = int(am.sum(1).max()); ids, am = ids[:, :m].to(DEV), am[:, :m].to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision() == "bf16"):
            lg = hf_model(input_ids=ids, attention_mask=am).logits.float()
        out.append(lg.softmax(1).cpu() if proba else lg.argmax(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, int)


@torch.no_grad()
def predict_logits(model, X, bs=1024):
    """Plain float32 logits of a tensor-in / logits-out model (deployment-fault tasks)."""
    model.eval(); out = []
    for i in range(0, X.shape[0], bs):
        out.append(model(X[i:i + bs].to(DEV)).float().cpu())
    return torch.cat(out)


_TOK = {}


def tokenizer(path: str | None = None):
    """The uncased WordPiece tokenizer of the text models (stored with the benchmark, so no download is needed)."""
    path = path or os.path.join(paths.eval_data_root(), "_tokenizer")
    if path not in _TOK:
        from transformers import AutoTokenizer
        _TOK[path] = AutoTokenizer.from_pretrained(path if os.path.isdir(path) else "distilbert-base-uncased")
    return _TOK[path]


def predict(wrapper, d, tok=None):
    """Predicted classes of a benchmark model (the wrapper built by doremi.models.build_model) on a dataset dict."""
    if not len(d["y"]):
        return np.zeros(0, int)
    wrapper = wrapper.to(DEV).eval()
    if d["kind"] == "txt":
        return predict_txt(wrapper.m, tok or tokenizer(), d["x"], D.TXT_MAXLEN[d["did"]])
    return predict_dense(wrapper, d["x"])
