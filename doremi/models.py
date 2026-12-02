"""Architectures of the benchmark models. `build_model(spec)` turns the `arch` entry of a task's public/arch.json
into an (uninitialised) module whose state dict matches the task's model.pt.

    v3_img   ResNet-18 with a CIFAR-style stem; input uint8 [B, 3, H, W]; normalises internally (buffers mean/std)
    v3_tab   MLP (2 hidden layers of 256 units by default); input raw feature values [B, D]; standardises internally
    v3_txt   DistilBERT classifier; input LongTensor [B, L] of WordPiece ids, -1 at padding positions
    cifar_resnet20 / cifar_mobilenetv2_x0_5   public CIFAR-10 models (deployment-fault tasks); input normalised images
    marian_next_token                         MarianMT translation model scored by next-token accuracy (deployment-fault task)
"""
from __future__ import annotations
import torch
import torch.nn as nn


class ImgNet(nn.Module):
    def __init__(self, K, mean, std):
        super().__init__()
        import torchvision
        m = torchvision.models.resnet18(num_classes=K)
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); m.maxpool = nn.Identity()
        self.net = m
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x.float() / 255.0 - self.mean) / self.std)


class TabNet(nn.Module):
    def __init__(self, D, K, mean, std, h=256, depth=2):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        layers = [nn.Linear(D, h), nn.ReLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(h, h), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Linear(h, K))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class TxtNet(nn.Module):
    """DistilBERT classifier behind a plain tensor interface (the Hugging Face model sits under `m.`)."""

    def __init__(self, config: dict):
        super().__init__()
        from transformers import DistilBertConfig, DistilBertForSequenceClassification
        self.m = DistilBertForSequenceClassification(DistilBertConfig(**config))

    def forward(self, X, chunk=64):
        outs = []
        for i in range(0, X.shape[0], chunk):
            x = X[i:i + chunk].long(); am = x >= 0; L = max(1, int(am.sum(1).max()))
            outs.append(self.m(input_ids=x[:, :L].clamp_min(0), attention_mask=am[:, :L].long()).logits)
        return torch.cat(outs)


class MarianNextToken(nn.Module):
    """forward(X) with X LongTensor [B, 2, L]: X[:, 0] = source ids, X[:, 1] = decoder input ids (starting with the decoder
    start token); padding positions hold -1. Returns the logits of the NEXT target token after the last decoder position.
    The output layer `m.lm_head.weight` is a separate tensor here (in the original checkpoint it is meant to equal the embedding)."""

    def __init__(self, config: dict, chunk: int = 64):
        super().__init__()
        from transformers import MarianConfig, MarianMTModel
        cfg = MarianConfig(**config); cfg.tie_word_embeddings = False
        self.m = MarianMTModel(cfg); self.pad = cfg.pad_token_id; self.chunk = chunk

    def forward(self, X):
        outs = []
        for i in range(0, X.shape[0], self.chunk):
            x = X[i:i + self.chunk].long()
            src, dec = x[:, 0], x[:, 1]
            sm, dm = (src >= 0), (dec >= 0)
            Ls = int(sm.sum(1).max()); Ld = int(dm.sum(1).max())
            src, sm, dec, dm = src[:, :Ls], sm[:, :Ls], dec[:, :Ld], dm[:, :Ld]
            h = self.m.model(input_ids=src.clamp_min(0).masked_fill(~sm, self.pad), attention_mask=sm.long(),
                             decoder_input_ids=dec.clamp_min(0).masked_fill(~dm, self.pad), decoder_attention_mask=dm.long()).last_hidden_state
            last = h[torch.arange(h.shape[0]), dm.sum(1) - 1]
            outs.append(self.m.lm_head(last) + self.m.final_logits_bias)
        return torch.cat(outs)


def build_model(spec: dict) -> nn.Module:
    kind = spec["arch"]
    if kind == "v3_img":
        return ImgNet(spec["K"], [0, 0, 0], [1, 1, 1])
    if kind == "v3_tab":
        D = spec["D"]
        return TabNet(D, spec["K"], torch.zeros(D), torch.ones(D), h=spec.get("h", 256), depth=spec.get("depth", 2))
    if kind == "v3_txt":
        return TxtNet(spec["config"])
    if kind == "cifar_resnet20":
        from ._vendor.cifar_models.resnet import CifarResNet, BasicBlock
        return CifarResNet(BasicBlock, [3, 3, 3], num_classes=10)
    if kind == "cifar_mobilenetv2_x0_5":
        from ._vendor.cifar_models.mobilenetv2 import MobileNetV2
        return MobileNetV2(num_classes=10, width_mult=0.5)
    if kind == "marian_next_token":
        return MarianNextToken(spec["config"])
    raise ValueError(f"unknown architecture {kind!r}")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
