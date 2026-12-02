"""TargetAPI: the only object through which an editor touches the target network.

It lives inside the sandbox process (see kernel.py) and enforces
  * permissions   what may be read / run / written under the run's tool tier
  * budgets       labelled examples, forward calls, forward samples
  * the ledger    every call is appended to a JSONL audit file
"""
from __future__ import annotations
import copy, json, time
import torch
import torch.nn as nn


class BudgetExceeded(Exception):
    pass


class AccessDenied(Exception):
    pass


class TargetAPI:
    def __init__(self, model: nn.Module, practice: dict, access: str, perm: dict, budget: dict, ledger_path: str, meta: dict):
        self._model = model.eval()
        self._orig = copy.deepcopy(model.state_dict())
        self._practice = practice
        self.access = access
        self.perm = perm
        self.budget = {"forward_samples": 4000, "forward_calls": 200, **(budget or {})}
        self.budget.setdefault("data_samples", self.budget["forward_samples"])
        self.budget.setdefault("edit_params", None)  # None = unlimited; otherwise max distinct entries changed vs original
        self.used = {"forward_samples": 0, "forward_calls": 0, "data_samples": 0}
        self._data_cursor = 0
        self._ledger = open(ledger_path, "a")
        self.meta = meta
        self._log("init", access=access, budget=self.budget)

    # ------------------------------------------------------------------ util
    def _log(self, op, **kw):
        self._ledger.write(json.dumps({"t": time.time(), "op": op, **kw}, default=str) + "\n"); self._ledger.flush()

    def _need(self, perm):
        if not self.perm[perm]:
            self._log("denied", perm=perm)
            raise AccessDenied(f"operation requires '{perm}' which is not allowed at access level {self.access}")

    # ------------------------------------------------------------------ info
    def describe(self) -> dict:
        """Architecture summary (always allowed): module tree, parameter names/shapes, input shape, n_classes."""
        info = {"input_shape": self.meta.get("input_shape"), "n_classes": self.meta.get("n_classes"),
                "n_params": sum(p.numel() for p in self._model.parameters()),
                "modules": [(n, m.__class__.__name__) for n, m in self._model.named_modules() if n],
                "parameters": {n: list(p.shape) for n, p in self._model.state_dict().items()},
                "notes": self.meta.get("input_note", ""), "task": self.meta.get("task_note", "")}
        self._log("describe")
        return info

    def budget_remaining(self) -> dict:
        out = {k: self.budget[k] - self.used[k] for k in self.used}
        if self.budget.get("edit_params") is not None:
            sd = self._model.state_dict()
            out["edit_params"] = self.budget["edit_params"] - sum(int((sd[k] != self._orig[k]).sum()) for k in sd)
        return out

    # ------------------------------------------------------------------ data
    def practice_data(self, n: int | None = None):
        """Labelled practice inputs (X, y), disclosed incrementally: each call returns the NEXT n unseen samples
        and counts them against the data budget (default n = all remaining). Never contains hidden-test samples."""
        self._need("practice")
        X, y = self._practice["X"], self._practice["y"]
        remaining = self.budget["data_samples"] - self.used["data_samples"]
        avail = min(remaining, X.shape[0] - self._data_cursor)
        n = avail if n is None else min(int(n), avail)
        if n <= 0:
            self._log("budget_exceeded", op="practice_data")
            raise BudgetExceeded(f"data budget exhausted: used {self.used['data_samples']} of {self.budget['data_samples']} samples")
        sl = slice(self._data_cursor, self._data_cursor + n)
        self._data_cursor += n; self.used["data_samples"] += n
        self._log("practice_data", n=n, cursor=self._data_cursor)
        return X[sl].clone(), y[sl].clone()

    # ------------------------------------------------------------------ weights
    def get_param(self, name: str) -> torch.Tensor:
        self._need("read_weights")
        self._log("get_param", name=name)
        return self._model.state_dict()[name].detach().clone()

    def state_dict(self) -> dict:
        self._need("read_weights")
        self._log("state_dict")
        return {k: v.detach().clone() for k, v in self._model.state_dict().items()}

    def set_param(self, name: str, value: torch.Tensor):
        """Overwrite one parameter/buffer tensor (shape must match). This is how a repair is made."""
        self._need("write_weights")
        sd = self._model.state_dict()
        if name not in sd:
            raise KeyError(name)
        if tuple(value.shape) != tuple(sd[name].shape):
            raise ValueError(f"shape mismatch for {name}: {tuple(value.shape)} vs {tuple(sd[name].shape)}")
        if self.budget.get("edit_params") is not None:
            # count distinct changed entries across ALL tensors if this write were applied
            total = sum(int((sd[k] != self._orig[k]).sum()) for k in sd if k != name) + int((value.to(sd[name].dtype) != self._orig[name]).sum())
            if total > self.budget["edit_params"]:
                self._log("edit_budget_exceeded", name=name, would_be=total)
                raise BudgetExceeded(f"edit budget exceeded: this write would leave {total} entries changed, limit {self.budget['edit_params']}")
        with torch.no_grad():
            sd[name].copy_(value.to(sd[name].dtype))
        delta = (sd[name] - self._orig[name]).abs()
        self._log("set_param", name=name, n_changed=int((delta > 0).sum()), max_abs_change=float(delta.max()))

    def load_state_dict(self, new_sd: dict):
        self._need("write_weights")
        for k, v in new_sd.items():
            self.set_param(k, v)

    def reset_weights(self):
        """Restore the original weights."""
        self._need("write_weights")
        with torch.no_grad():
            self._model.load_state_dict(self._orig)
        self._log("reset_weights")

    def diff_summary(self) -> dict:
        """How far the current weights are from the original (always allowed)."""
        sd = self._model.state_dict()
        out = {}
        for k in sd:
            d = (sd[k].float() - self._orig[k].float())
            n = int((d != 0).sum())
            if n:
                out[k] = {"n_changed": n, "l2": float(d.norm()), "max_abs": float(d.abs().max())}
        return out

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, X: torch.Tensor, return_internals: bool = False):
        """Run the (current, possibly edited) model. Counts against the forward budget.
        Returns logits, or (logits, dict_of_internal_activations) when return_internals is True (never allowed in this benchmark)."""
        self._need("forward")
        if return_internals:
            self._need("internals")
        n = int(X.shape[0])
        if self.used["forward_calls"] + 1 > self.budget["forward_calls"] or self.used["forward_samples"] + n > self.budget["forward_samples"]:
            self._log("budget_exceeded", n=n)
            raise BudgetExceeded(f"forward budget exhausted: used {self.used}, limit {self.budget}")
        self.used["forward_calls"] += 1; self.used["forward_samples"] += n
        self._log("forward", n=n, internals=return_internals)
        acts = {}
        hooks = []
        if return_internals:
            for name, mod in self._model.named_modules():
                if name and not any(isinstance(mod, t) for t in (nn.Sequential,)):
                    hooks.append(mod.register_forward_hook(lambda m, i, o, name=name: acts.__setitem__(name, o.detach().clone())))
        try:
            logits = self._model(X)
        finally:
            for h in hooks:
                h.remove()
        return (logits, acts) if return_internals else logits

    # ------------------------------------------------------------------ submit
    def export_patch(self) -> dict:
        """Return {name: delta_tensor} for every changed tensor (the harness persists it)."""
        sd = self._model.state_dict()
        return {k: (sd[k].float() - self._orig[k].float()) for k in sd if not torch.equal(sd[k], self._orig[k])}
