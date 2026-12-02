"""The editing sandbox: a persistent Python kernel in a subprocess that holds the target model.

The editor's code is exec'd in the kernel's namespace; stdout / stderr are captured and truncated. Isolation uses Linux
namespaces (`unshare -rmn`, no root needed) and a private root file system:

  network     a new, empty network namespace: no internet, no localhost services
  filesystem  the kernel is chroot-ed into a fresh tmpfs that contains only: the system directories (/usr, /etc, ...),
              the Python installation, this package's source, and the run's own folder (mounted at /work). Home
              directories, data disks, caches, other runs and the benchmark's hidden files do not exist in there.
  data        only the labelled examples allowed by the run's condition are copied into the run folder: under P1 the
              sandbox contains no labelled example at all, under P2 exactly five
  secrets     the kernel starts from a minimal environment (no API keys or tokens are inherited)
  gradients   autograd is switched off and the entry points that would switch it on raise an error

Call budgets (forward calls, forward samples) and the tool tier are enforced by the `target` object. They are bookkeeping
inside one Python process, not a security boundary: an editor may still rebuild the model from the weights it is allowed to
read and run that copy, which the protocol permits ("you may compute anything you like from weights").

Protocol: JSON lines over stdin / stdout. {"code": str} -> {"ok", "stdout", "stderr", "budget_remaining"};
{"cmd": "finish"} -> the weight changes are written as a patch file and the kernel exits.
"""
from __future__ import annotations
import functools, json, os, shlex, shutil, subprocess, sys, tempfile, threading

KERNEL = r'''
import sys, json, io, contextlib, traceback, os
import torch, numpy as np
torch.set_grad_enabled(False)
sys.path.insert(0, os.environ["DOREMI_ROOT"])
from doremi.models import build_model
from doremi.sandbox.target_api import TargetAPI, BudgetExceeded, AccessDenied
cfg = json.load(open(os.environ["DOREMI_SANDBOX_CFG"]))
meta = json.load(open(cfg["arch_json"]))
model = build_model(meta["arch"]); model.load_state_dict(torch.load(cfg["model_pt"], map_location="cpu")); model.eval()
practice = torch.load(cfg["practice_pt"], map_location="cpu")
_api = TargetAPI(model, practice, cfg["access"], cfg["permissions"], cfg.get("budget") or {}, cfg["ledger"], meta)
try: os.remove(os.environ["DOREMI_SANDBOX_CFG"])  # the cfg is not for the editor
except OSError: pass
for _k in ("DOREMI_SANDBOX_CFG", "DOREMI_ROOT"):
    os.environ.pop(_k, None)
MAX = cfg.get("max_output_chars", 6000); _patch_out = cfg["patch_out"]
del cfg, model, practice

class _Proxy:
    """Exposes only the public TargetAPI methods."""
    __slots__ = ()
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(_api, name)
    def __dir__(self):
        return [n for n in dir(_api) if not n.startswith("_")]
target = _Proxy()

def _no_grad(*a, **k):
    raise RuntimeError("gradient computation is disabled in this benchmark")
_orig_sge = torch.set_grad_enabled
class _SetGrad:
    """torch.set_grad_enabled replacement: False is allowed (torch.no_grad uses it); True is refused."""
    def __init__(self, mode):
        if mode: _no_grad()
        self._ctx = _orig_sge(False)
    def __enter__(self): return self._ctx.__enter__()
    def __exit__(self, *a): return self._ctx.__exit__(*a)
torch.set_grad_enabled = _SetGrad
torch.enable_grad = _no_grad
torch.autograd.grad = _no_grad
torch.autograd.backward = _no_grad
torch.Tensor.backward = _no_grad
torch.Tensor.requires_grad_ = _no_grad
ns = {"vocab": meta.get("vocab"), "target": target, "torch": torch, "np": np, "json": json, "__name__": "__sandbox__"}
def trunc(s):
    return s if len(s) <= MAX else s[:MAX//2] + f"\n...[truncated {len(s)-MAX} chars]...\n" + s[-MAX//2:]
for line in sys.stdin:
    req = json.loads(line)
    if req.get("cmd") == "finish":
        patch = target.export_patch()
        torch.save(patch, _patch_out)
        json.dump({"used": target.used, "diff": target.diff_summary()}, open(_patch_out + ".json", "w"), indent=1)
        sys.stdout.write(json.dumps({"ok": True, "n_tensors_changed": len(patch)}) + "\n"); sys.stdout.flush()
        break
    out, err = io.StringIO(), io.StringIO(); ok = True
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            exec(compile(req["code"], "<editor>", "exec"), ns)
        except Exception:
            ok = False; traceback.print_exc(file=err)
    sys.stdout.write(json.dumps({"ok": ok, "stdout": trunc(out.getvalue()), "stderr": trunc(err.getvalue()),
                                 "budget_remaining": target.budget_remaining()}) + "\n"); sys.stdout.flush()
'''

# environment variables the kernel inherits; everything else (API keys, tokens, proxy settings, cache locations) is dropped
_ENV_KEEP = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "LD_LIBRARY_PATH", "TZ")
_SYSTEM_DIRS = ("usr", "bin", "sbin", "lib", "lib32", "lib64", "libx32", "etc")
STARTUP_TIMEOUT = 900     # loading torch and a large model can take a while on a cold disk


class IsolationUnavailable(RuntimeError):
    pass


@functools.lru_cache(maxsize=1)
def isolation_available() -> bool:
    """Can this machine build the private root (user + mount + network namespace, tmpfs, recursive binds, chroot)?"""
    if not (shutil.which("unshare") and _chroot()):
        return False
    d = tempfile.mkdtemp(prefix="doremi_probe_")
    try:
        q = shlex.quote(d)
        test = (f"mount -t tmpfs tmpfs {q} && mkdir {q}/usr {q}/proc {q}/dev && mount --rbind /usr {q}/usr && mount --rbind /proc {q}/proc "
                f"&& mount --rbind /dev {q}/dev")
        return subprocess.run(["unshare", "-rmn", "sh", "-c", test], capture_output=True).returncode == 0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _chroot():
    return shutil.which("chroot") or next((p for p in ("/usr/sbin/chroot", "/sbin/chroot") if os.path.exists(p)), None)


def _under(path, roots):
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)


def _keep_paths(python, package_dir):
    """What the kernel needs besides the system directories: the Python installation(s), site-packages, this package."""
    keep = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, package_dir,
            os.path.dirname(os.path.dirname(os.path.realpath(python))), os.path.dirname(os.path.dirname(os.path.abspath(python)))}
    keep |= {p for p in sys.path if p and os.path.isdir(p) and ("site-packages" in p or "dist-packages" in p)}
    keep |= {p for p in os.environ.get("DOREMI_SANDBOX_KEEP", "").split(":") if p}
    keep = sorted({os.path.abspath(k) for k in keep if os.path.isdir(k)})
    system = ["/" + d for d in _SYSTEM_DIRS]
    keep = [k for k in keep if not _under(k, system) and k != "/"]
    return [k for k in keep if not any(o != k and _under(k, [o]) for o in keep)]     # drop paths nested in another kept path


class Sandbox:
    """cfg keys: workdir, arch_json, model_pt, practice_pt, access, permissions, budget, ledger, patch_out,
    [exec_timeout, cuda_devices, max_output_chars]. All files must lie in the run folder (the common parent of workdir,
    ledger and patch_out), which becomes /work inside the sandbox."""

    def __init__(self, cfg: dict, isolation: str = "require", python: str | None = None):
        self.cfg = cfg; self.timeout = cfg.get("exec_timeout", 180); self.mnt = None
        self.network_isolated = False; self.fs_visible = None
        python = python or sys.executable
        package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../doremi
        root = os.path.dirname(package_dir)
        if isolation not in ("require", "auto", "off"):
            raise ValueError(isolation)
        isolate = isolation != "off" and isolation_available()
        if isolation == "require" and not isolate:
            raise IsolationUnavailable(
                "this machine cannot build the sandbox (it needs Linux with unprivileged user namespaces: `unshare -rmn`, tmpfs and "
                "chroot). For debugging only, `--isolation off` runs the editor's code without isolation: such runs are marked "
                "network_isolated=false and are not comparable with published results.")
        os.makedirs(cfg["workdir"], exist_ok=True)
        inner_cfg = dict(cfg)
        tr = lambda p: p
        real_work = os.path.commonpath([os.path.abspath(cfg["workdir"])] + [os.path.dirname(os.path.abspath(cfg[k])) for k in ("ledger", "patch_out")])
        for k in ("arch_json", "model_pt", "practice_pt"):
            if not _under(os.path.abspath(cfg[k]), [real_work]):
                raise ValueError(f"{k} must be inside the run folder {real_work}")
        if isolate:
            def tr(pth):
                a = os.path.abspath(pth)
                return "/work" + a[len(real_work):] if _under(a, [real_work]) else pth
            for k in ("workdir", "arch_json", "model_pt", "practice_pt", "ledger", "patch_out"):
                inner_cfg[k] = tr(inner_cfg[k])
        cfg_path = os.path.join(cfg["workdir"], "sandbox_cfg.json")
        json.dump(inner_cfg, open(cfg_path, "w"))
        kernel_path = os.path.join(cfg["workdir"], "_kernel.py")
        open(kernel_path, "w").write(KERNEL)
        env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
        env.update({"DOREMI_ROOT": root, "DOREMI_SANDBOX_CFG": tr(cfg_path), "CUDA_VISIBLE_DEVICES": cfg.get("cuda_devices", ""),
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                    "HOME": "/tmp" if isolate else os.environ.get("HOME", "/tmp")})
        cmd = [python, "-I", tr(kernel_path)]
        if isolate:
            self.mnt = tempfile.mkdtemp(prefix="doremi_sb_"); R = os.path.join(self.mnt, "root"); os.makedirs(R)
            keep = _keep_paths(python, package_dir); q = shlex.quote
            sh = ["set -e", f"R={q(R)}", 'mount -t tmpfs -o mode=755 tmpfs "$R"']
            sh.append('for d in ' + " ".join(_SYSTEM_DIRS) + '; do if [ -L /$d ]; then ln -s "$(readlink /$d)" "$R/$d"; '
                      'elif [ -d /$d ]; then mkdir "$R/$d"; mount --rbind /$d "$R/$d"; fi; done')
            sh.append('for d in dev proc sys; do mkdir "$R/$d"; mount --rbind /$d "$R/$d"; done')
            sh.append('mkdir "$R/tmp"; chmod 1777 "$R/tmp"')
            for k in keep:
                sh.append(f'mkdir -p "$R"{q(k)}; mount --rbind {q(k)} "$R"{q(k)}')
            sh.append(f'mkdir "$R/work"; mount --bind {q(real_work)} "$R/work"')
            inner = f"cd {q(tr(os.path.abspath(cfg['workdir'])))} && exec " + " ".join(q(c) for c in cmd)
            sh.append(f'exec {q(_chroot())} "$R" /bin/sh -c {q(inner)}')
            cmd = ["unshare", "-rmn", "sh", "-c", "\n".join(sh)]
            self.network_isolated = True; self.fs_visible = ["/" + d for d in _SYSTEM_DIRS] + keep + ["/work"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(cfg["workdir"], "kernel.stderr"), "a"),
                                     text=True, cwd=cfg["workdir"], env=env)
        r = self._rpc({"code": ""}, timeout=STARTUP_TIMEOUT)     # wait until the model is loaded; fail early if the kernel cannot start
        if r.get("dead"):
            err = open(os.path.join(cfg["workdir"], "kernel.stderr")).read()[-2000:]
            self.close()
            raise RuntimeError("the sandbox kernel did not start:\n" + err)

    def _rpc(self, obj: dict, timeout=None) -> dict:
        timeout = timeout or self.timeout
        try:
            self.proc.stdin.write(json.dumps(obj) + "\n"); self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return {"ok": False, "stdout": "", "stderr": "kernel is not running (see kernel.stderr)", "dead": True}
        result = {}

        def reader():
            result["line"] = self.proc.stdout.readline()
        t = threading.Thread(target=reader, daemon=True); t.start(); t.join(timeout)
        if t.is_alive():
            self.proc.kill()
            return {"ok": False, "stdout": "", "stderr": f"execution exceeded {timeout}s and the kernel was killed; state is lost", "dead": True}
        line = result.get("line", "")
        if not line:
            return {"ok": False, "stdout": "", "stderr": "kernel died (see kernel.stderr)", "dead": True}
        return json.loads(line)

    def run(self, code: str) -> dict:
        return self._rpc({"code": code})

    def finish(self) -> dict:
        r = {}
        try:
            r = self._rpc({"cmd": "finish"})
            if r.get("dead"):
                import torch
                torch.save({}, self.cfg["patch_out"]); json.dump({"used": {}, "diff": {}, "dead": True}, open(self.cfg["patch_out"] + ".json", "w"))
        finally:
            try:
                self.proc.stdin.close(); self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
            self._cleanup()
        return r

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self._cleanup()

    def _cleanup(self):
        if self.mnt:
            shutil.rmtree(self.mnt, ignore_errors=True); self.mnt = None
