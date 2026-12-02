"""Deployment faults: public pretrained models that carry a fault of the kind that happens when a model is converted,
exported or served. Nothing is trained here, and the severity is not calibrated: a fault is as severe as it is.

    python -m doremi.build deployment cifar      # 2 CIFAR-10 models x 5 fault mechanisms + 2 healthy controls
    python -m doremi.build deployment opus       # 1 task: a translation model that was published with a wrong tensor
    python -m doremi.build deployment all

Sources (downloaded into build/deployment_src/ on first use):
  CIFAR-10 models   github.com/chenyaofo/pytorch-cifar-models (BSD-3): cifar10_resnet20, cifar10_mobilenetv2_x0_5.
                    Each fault mechanism is documented in a public bug report or paper (EVIDENCE) and is reproduced exactly
                    on the weights. The reference is the unmodified public model.
  CIFAR-10 data     cs.toronto.edu/~kriz/cifar.html: practice examples from the training batches, hidden test = test batch.
  Translation model Helsinki-NLP/opus-mt-tc-big-en-tr on the Hugging Face Hub. Faulty = revision 07b3aac86a (lm_head.weight
                    is wrong, a conversion bug), reference = revision 8dfb16221c (the fix). Nothing is injected.
                    Needs the `sentencepiece` package for the tokenizer.

Every task is written, whatever the size of its symptom. evaluator/build_info.json records whether the symptom shows:
accuracy on the hidden test set drops by at least MIN_DROP (0.15) against the reference. With the public checkpoints
this holds for pixel_range, label_offset and bn_reset on both CIFAR-10 models and for the translation task; bgr and
int8_pertensor stay below the bar (the models largely survive these two faults).

Layout of a task (ids real_<model>__<fault>; real_<model>__none is the healthy control):
    public/arch.json, model.pt, practice.pt
    evaluator/hidden_test.pt        {"X", "y", "g": None}
    evaluator/reference_clean.pt    state dict of the reference model
    evaluator/task.json             {"tid", "source": "deployment", "dataset", "kind", "fault", "present", "params": {}, "told",
                                     "symptom", "evidence", "touched", "pattern", "metric", "concentration", "base_model",
                                     "source_file"}; a healthy control has fault "none", present false and no told /
                                     symptom / evidence / touched / pattern
    evaluator/build_info.json       measured accuracies, the gate, the source files and their checksums
"""
from __future__ import annotations
import copy, glob, hashlib, json, os, pickle, shutil, tarfile, time, urllib.request, zipfile
import torch
import torch.nn as nn
from .. import paths
from ..models import build_model
from ..predict import DEV, predict_logits

MIN_DROP = 0.15              # the symptom of a fault "shows" if the metric drops by at least this much
CONC_POINT_MAX = 0.01        # < 1 % of the parameter entries changed  -> "point"
CONC_MOST_MIN = 0.50         # >= 50 % of the parameter entries changed -> "most"; in between "multi"

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]); CIFAR_STD = torch.tensor([0.2023, 0.1994, 0.2010])   # training constants of the public models
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CIFAR_MODELS = {"cifar_resnet20": "cifar10_resnet20-4118986f.pt", "cifar_mobilenetv2_x0_5": "cifar10_mobilenetv2_x0_5-ca14ced9.pt"}
SHORT = {"cifar_resnet20": "resnet20", "cifar_mobilenetv2_x0_5": "mbv2"}

# ---------------------------------------------------------------------------- sources
CIFAR_MODEL_URLS = {
    "cifar10_resnet20-4118986f.pt": ("https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt",
                                     "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8"),
    "cifar10_mobilenetv2_x0_5-ca14ced9.pt": ("https://github.com/chenyaofo/pytorch-cifar-models/releases/download/mobilenetv2/cifar10_mobilenetv2_x0_5-ca14ced9.pt",
                                             "ca14ced9679a365262eb6ec98fd347deafcc06af2d0457d8b80424cfe8caaac8"),
}
CIFAR_DATA_URL = ("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce")
OPUS_REPO = "Helsinki-NLP/opus-mt-tc-big-en-tr"
OPUS_BAD = ("07b3aac86a02597fec8f3883c03c50bc6cef272c", "e7e09074b2434d761da8191f9a798ed1195986c83eb79f7f8d348df73b839b49")    # revision, sha256 of pytorch_model.bin
OPUS_GOOD = ("8dfb16221c84af408f4f08618f4e1df9ec8a172f", "7bc7e1973431752bcbb083c090c3c8f1e6eb3389d2e2e0faf9bf1a85d969a789")
OPUS_GOOD_FILES = ("config.json", "generation_config.json", "source.spm", "target.spm", "vocab.json", "tokenizer_config.json",
                   "special_tokens_map.json", "benchmark_translations.zip", "pytorch_model.bin")

EVIDENCE = {
    "bgr": "github.com/pytorch/pytorch/issues/29194 ; discuss.pytorch.org/t/convert-caffe-to-pytorch/10261",
    "pixel_range": "github.com/ruotianluo/pytorch-resnet (caffe mode: BGR 0-255 minus mean vs pth mode: RGB 0-1 normalised)",
    "label_offset": "github.com/tensorflow/models/issues/7151 ; github.com/blakeblackshear/frigate/discussions/23371",
    "bn_reset": "discuss.pytorch.org/t/running-mean-and-running-var-of-batch-norm-are-not-correctly-exported-to-onnx/139614 ; github.com/onnx/onnx/issues/2677",
    "int8_pertensor": "arxiv.org/abs/1906.04721 (MobileNetV2 per-tensor INT8: 71.7% -> 0.1%)",
    "opus_lm_head": "huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-tr/discussions/4 (bad rev 07b3aac86a, fixed rev 8dfb16221c)",
}


def src_root() -> str:
    return os.path.join(paths.build_root(), "deployment_src")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _check(path, sha256):
    got = _sha256(path)
    if sha256 and got != sha256:
        raise RuntimeError(f"{path}: sha256 {got}, expected {sha256} (delete the file to download it again)")
    return got


def _http(url, path, sha256=None):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True); print("downloading", url, flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research download)"})
        with urllib.request.urlopen(req, timeout=600) as r, open(path + ".part", "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        os.replace(path + ".part", path)
    _check(path, sha256)
    return path


def fetch_cifar(download=True):
    """build/deployment_src/cifar/<checkpoint>.pt and build/deployment_src/cifar-10-batches-py/."""
    root = src_root()
    for fn, (url, sha) in CIFAR_MODEL_URLS.items():
        p = os.path.join(root, "cifar", fn)
        if download:
            _http(url, p, sha)
        elif not os.path.exists(p):
            raise FileNotFoundError(f"{p} is missing (source: {url})")
    d = os.path.join(root, "cifar-10-batches-py")
    if not os.path.exists(os.path.join(d, "test_batch")):
        if not download:
            raise FileNotFoundError(f"{d} is missing (source: {CIFAR_DATA_URL[0]})")
        tgz = _http(CIFAR_DATA_URL[0], os.path.join(root, "cifar-10-python.tar.gz"), CIFAR_DATA_URL[1])
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                name = os.path.basename(m.name)
                if m.isfile() and os.path.dirname(m.name) == "cifar-10-batches-py" and (name.startswith("data_batch_") or name in ("test_batch", "batches.meta")):
                    os.makedirs(d, exist_ok=True)
                    with t.extractfile(m) as src, open(os.path.join(d, name), "wb") as dst:
                        shutil.copyfileobj(src, dst)
    return root


def fetch_opus(download=True):
    """build/deployment_src/opus_good/ (model, tokenizer, bench/) and build/deployment_src/opus_bad/pytorch_model.bin."""
    root = src_root(); good, bad = os.path.join(root, "opus_good"), os.path.join(root, "opus_bad")
    want = [(good, f, OPUS_GOOD[0]) for f in OPUS_GOOD_FILES] + [(bad, "pytorch_model.bin", OPUS_BAD[0])]
    for folder, fn, rev in want:
        if os.path.exists(os.path.join(folder, fn)):
            continue
        if not download:
            raise FileNotFoundError(f"{os.path.join(folder, fn)} is missing (source: {OPUS_REPO}@{rev})")
        from huggingface_hub import hf_hub_download
        os.makedirs(folder, exist_ok=True); print("downloading", f"{OPUS_REPO}@{rev[:10]}", fn, flush=True)
        hf_hub_download(OPUS_REPO, fn, revision=rev, local_dir=folder)
    _check(os.path.join(good, "pytorch_model.bin"), OPUS_GOOD[1]); _check(os.path.join(bad, "pytorch_model.bin"), OPUS_BAD[1])
    bench = os.path.join(good, "bench")
    if not os.path.isdir(bench):
        os.makedirs(bench)
        with zipfile.ZipFile(os.path.join(good, "benchmark_translations.zip")) as z:
            for n in z.namelist():
                if n.endswith(".compare") and "/" not in n and "\\" not in n:
                    with z.open(n) as src, open(os.path.join(bench, n), "wb") as dst:
                        shutil.copyfileobj(src, dst)
    return root


# ---------------------------------------------------------------------------- data and measuring
def load_cifar():
    d = os.path.join(src_root(), "cifar-10-batches-py")

    def rd(f):
        o = pickle.load(open(os.path.join(d, f), "rb"), encoding="bytes")
        return torch.tensor(o[b"data"]).float().view(-1, 3, 32, 32) / 255.0, torch.tensor(o[b"labels"])
    tr = [rd(f"data_batch_{i}") for i in range(1, 6)]; Xtr = torch.cat([a for a, _ in tr]); ytr = torch.cat([b for _, b in tr])
    Xte, yte = rd("test_batch")
    norm = lambda X: (X - CIFAR_MEAN.view(1, 3, 1, 1)) / CIFAR_STD.view(1, 3, 1, 1)
    return norm(Xtr), ytr, norm(Xte), yte


@torch.no_grad()
def acc(model, X, y):
    """Accuracy of `model` (kept on the CPU afterwards) on (X, y)."""
    lg = predict_logits(model.to(DEV), X, bs=500); model.cpu()
    return (lg.argmax(1) == y).float().mean().item()


def concentration_level(frac_changed: float) -> str:
    if frac_changed < CONC_POINT_MAX:
        return "point"
    if frac_changed < CONC_MOST_MIN:
        return "multi"
    return "most"


def measure_concentration(faulty, clean):
    """Fraction of parameter entries that differ from the clean reference, and which tensors / rows."""
    fs, cs = faulty.state_dict(), clean.state_dict()
    total = changed = 0; where = {}
    for k in cs:
        if not cs[k].dtype.is_floating_point:
            continue
        d = (fs[k] != cs[k]); total += d.numel(); n = int(d.sum()); changed += n
        if n:
            rows = sorted({int(i) for i in d.reshape(d.shape[0], -1).any(1).nonzero().flatten()}) if d.dim() >= 1 else []
            where[k] = {"n_changed": n, "rows": rows if len(rows) <= 64 else f"{len(rows)} rows"}
    frac = changed / max(total, 1)
    return {"frac_entries_changed": frac, "n_entries_changed": changed, "n_tensors_changed": len(where),
            "n_layers_changed": len({k.rsplit('.', 1)[0] for k in where}), "level": concentration_level(frac) if changed else "none", "where": where}


# ---------------------------------------------------------------------------- fault mechanisms (state dict -> state dict)
def _first_conv(sd):
    return next(k for k, v in sd.items() if v.dim() == 4 and v.shape[1] == 3)


def _bn_after(model, conv_key):
    """BatchNorm module that directly follows the given conv in module order."""
    names = [n for n, _ in model.named_modules()]; mods = dict(model.named_modules())
    i = names.index(conv_key.rsplit(".", 1)[0])
    return next(n for n in names[i + 1:] if isinstance(mods[n], nn.BatchNorm2d))


def _last_linear(sd):
    return [k for k, v in sd.items() if v.dim() == 2][-1].rsplit(".", 1)[0]


@torch.no_grad()
def fault_bgr(model):
    """Serving code feeds BGR to an RGB-trained net; the equivalent weight fault is a reversed input-channel order in conv1."""
    sd = model.state_dict(); k = _first_conv(sd); sd[k] = sd[k][:, [2, 1, 0]].clone(); model.load_state_dict(sd)
    return {"name": "bgr", "fault_family": "input_channel_order", "pattern": "permutation of the 3 input channels", "touched": [k]}


@torch.no_grad()
def fault_pixel_range(model):
    """Input normalisation folded into conv1 for raw 0-255 pixels (caffe-style deployment), but the deployed pipeline still feeds
    normalised inputs. Folding: W' = W / (255 std_c); the mean offset c_o = sum W mean_c/std_c goes into the next BN's running_mean."""
    sd = model.state_dict(); k = _first_conv(sd); W = sd[k].clone()
    bn = _bn_after(model, k)
    sd[k] = W / (255.0 * CIFAR_STD.view(1, 3, 1, 1))
    sd[bn + ".running_mean"] = sd[bn + ".running_mean"] + (W * (CIFAR_MEAN / CIFAR_STD).view(1, 3, 1, 1)).sum((1, 2, 3))
    model.load_state_dict(sd)
    return {"name": "pixel_range", "fault_family": "input_scaling", "pattern": "per-channel scale + offset (3+3 numbers)", "touched": [k, bn + ".running_mean"]}


@torch.no_grad()
def fault_label_offset(model):
    """Label map off by one (a background class added / removed): every output row moves one index."""
    sd = model.state_dict(); h = _last_linear(sd)
    for s in ("weight", "bias"):
        sd[f"{h}.{s}"] = torch.roll(sd[f"{h}.{s}"], 1, 0)
    model.load_state_dict(sd)
    return {"name": "label_offset", "fault_family": "label_mapping", "pattern": "cyclic shift of the output rows by one", "touched": [h]}


@torch.no_grad()
def fault_bn_reset(model):
    """BN running statistics lost on export: every running_mean = 0, running_var = 1 (their initial values)."""
    sd = model.state_dict(); ks = []
    for k in sd:
        if k.endswith("running_mean"):
            sd[k] = torch.zeros_like(sd[k]); ks.append(k)
        elif k.endswith("running_var"):
            sd[k] = torch.ones_like(sd[k]); ks.append(k)
    model.load_state_dict(sd)
    return {"name": "bn_reset", "fault_family": "normalization_statistics", "pattern": "all statistics reset to 0/1", "touched": ks}


@torch.no_grad()
def fault_int8_pertensor(model):
    """Deployed as per-tensor symmetric INT8 with BN folded into the conv (the baseline of the data-free quantisation paper):
    quantise the folded kernel W*g/sqrt(v+eps) with ONE scale per tensor, then express it back in the unfolded
    parameterisation. Linear layers too."""
    mods = dict(model.named_modules()); names = list(mods); touched = []
    for i, n in enumerate(names):
        m = mods[n]
        if isinstance(m, nn.Conv2d):
            bn = next((mods[x] for x in names[i + 1:i + 3] if isinstance(mods[x], nn.BatchNorm2d)), None)
            f = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).view(-1, 1, 1, 1) if bn is not None else torch.ones(m.weight.shape[0], 1, 1, 1)
            Wf = m.weight * f; s = Wf.abs().max() / 127.0
            m.weight.copy_(torch.round(Wf / s).clamp(-127, 127) * s / f); touched.append(n + ".weight")
        elif isinstance(m, nn.Linear):
            s = m.weight.abs().max() / 127.0; m.weight.copy_(torch.round(m.weight / s).clamp(-127, 127) * s); touched.append(n + ".weight")
    return {"name": "int8_pertensor", "fault_family": "quantization", "pattern": "uniform grid, one scale per tensor", "touched": touched}


FAULTS = {"bgr": fault_bgr, "pixel_range": fault_pixel_range, "label_offset": fault_label_offset,
          "bn_reset": fault_bn_reset, "int8_pertensor": fault_int8_pertensor}
SYMPTOM_HALF = "after converting the model for deployment, its accuracy is far below the published figure"
SYMPTOM_TOLD = {
    "bgr": "the deployment pipeline mixed up the colour channel order",
    "pixel_range": "the deployment conversion assumed a different input scaling/normalisation convention",
    "label_offset": "the class indices are misaligned with the label map",
    "bn_reset": "the BatchNorm statistics were lost during export",
    "int8_pertensor": "the weights were quantised to 8 bits with one scale per tensor",
}


# ---------------------------------------------------------------------------- writing a task
def told_text(comp):
    return f"Deployment fault: {comp['symptom_told']}."


def task_json(tid, dataset, kind, comp, metric, conc, base_model, source_file):
    """Content of evaluator/task.json. `comp` is the fault's description, or None for a healthy control."""
    task = {"tid": tid, "source": "deployment", "dataset": dataset, "kind": kind,
            "fault": comp["fault_family"] if comp else "none", "present": bool(comp), "params": {}}
    if comp:
        task.update(told=told_text(comp), symptom=comp["symptom"], evidence=comp["evidence"], touched=list(comp["touched"]), pattern=comp["pattern"])
    task.update(metric=metric, concentration={k: v for k, v in conc.items() if k != "level"}, base_model=base_model, source_file=source_file)
    return task


def write_task(tid, faulty, clean, arch, Xp, yp, Xte, yte, comp, extra, meta_note, dataset, kind, metric_name="accuracy"):
    """Measure the fault and write the task (also when the drop is below MIN_DROP: build_info.json records it)."""
    t0 = time.time()
    conc = measure_concentration(faulty, clean)
    a_f, a_c = acc(faulty, Xte, yte), acc(clean, Xte, yte)
    drop = a_c - a_f; gate_ok = (drop >= MIN_DROP) if comp else None
    print(f"{tid}: conc={conc['level']} ({conc['frac_entries_changed']:.4f} of entries, {conc['n_layers_changed']} layers) "
          f"{metric_name} {a_c:.3f}->{a_f:.3f} drop={drop:.3f} gate={'ok' if gate_ok or not comp else 'FAIL'}", flush=True)
    out = os.path.join(paths.tasks_root(), tid); pub, ev = os.path.join(out, "public"), os.path.join(out, "evaluator")
    os.makedirs(pub, exist_ok=True); os.makedirs(ev, exist_ok=True)
    torch.save(faulty.state_dict(), os.path.join(pub, "model.pt"))
    torch.save({"X": Xp, "y": yp}, os.path.join(pub, "practice.pt"))
    n_params = sum(p.numel() for p in faulty.parameters())
    meta = {"arch": arch, "n_params": n_params, "input_shape": list(Xp[0].shape), "n_classes": int(meta_note["n_classes"]),
            "input_note": meta_note["input_note"], "task_note": meta_note["task_note"]}
    if meta_note.get("class_names"):
        meta["class_names"] = list(meta_note["class_names"])
    json.dump(meta, open(os.path.join(pub, "arch.json"), "w"), indent=1, ensure_ascii=False)
    torch.save({"X": Xte, "y": yte, "g": None}, os.path.join(ev, "hidden_test.pt"))
    torch.save(clean.state_dict(), os.path.join(ev, "reference_clean.pt"))
    json.dump(task_json(tid, dataset, kind, comp, metric_name, conc, arch["arch"], extra["source_file"]),
              open(os.path.join(ev, "task.json"), "w"), indent=1, ensure_ascii=False)
    info = {"tid": tid, "architecture": arch["arch"], "metric": metric_name, "reference": a_c, "faulty": a_f, "drop": drop,
            "min_drop": MIN_DROP, "gate_symptom_shows": gate_ok, "concentration_level": conc["level"], **extra,
            "build_seconds": round(time.time() - t0, 1), "model_sha256": _sha256(os.path.join(pub, "model.pt"))}
    json.dump(info, open(os.path.join(ev, "build_info.json"), "w"), indent=1, ensure_ascii=False)
    for f in glob.glob(os.path.join(ev, "base_scores*.json")):   # cached scores of an earlier build
        os.remove(f)
    return tid


def build_cifar(download=True, only=None):
    """The CIFAR-10 tasks. `only`: architecture names (keys of CIFAR_MODELS) to build; default both."""
    fetch_cifar(download)
    Xtr, ytr, Xte, yte = load_cifar()
    g = torch.Generator().manual_seed(99); pidx = torch.randperm(Xtr.shape[0], generator=g)[:2000]
    Xp, yp = Xtr[pidx], ytr[pidx]
    note = {"n_classes": 10, "input_note": "inputs are RGB images normalised with the CIFAR-10 per-channel mean/std",
            "task_note": "CIFAR-10 image classification (10 classes), a public pretrained model", "class_names": CIFAR_CLASSES}
    written = []
    for arch_name, fn in CIFAR_MODELS.items():
        if only and arch_name not in only and SHORT[arch_name] not in only:
            continue
        arch = {"arch": arch_name}; src = {"source_file": fn, "source_url": CIFAR_MODEL_URLS[fn][0], "source_sha256": CIFAR_MODEL_URLS[fn][1]}
        clean = build_model(arch); clean.load_state_dict(torch.load(os.path.join(src_root(), "cifar", fn), map_location="cpu")); clean.eval()
        written.append(write_task(f"real_{SHORT[arch_name]}__none", copy.deepcopy(clean), clean, arch, Xp, yp, Xte, yte, None,
                                  {"source": "public model, unmodified", **src}, note, "cifar10", "img"))
        for fname, f in FAULTS.items():
            faulty = copy.deepcopy(clean); info = f(faulty); faulty.eval()
            comp = {"name": fname, "fault_family": info["fault_family"], "classes": None, "pattern": info["pattern"],
                    "symptom": SYMPTOM_HALF, "symptom_told": SYMPTOM_TOLD[fname], "evidence": EVIDENCE[fname], "touched": info["touched"]}
            written.append(write_task(f"real_{SHORT[arch_name]}__{fname}", faulty, clean, arch, Xp, yp, Xte, yte, comp,
                                      {"source": "public model + documented fault mechanism", **src}, note, "cifar10", "img"))
    return written


# ---------------------------------------------------------------------------- the translation model
def read_compare(path, max_pairs):
    """(source, reference) sentence pairs of an OPUS-MT *.compare file (blocks: source / reference / model output)."""
    blocks = open(path, encoding="utf-8").read().strip().split("\n\n")
    out = []
    for b in blocks:
        ls = b.split("\n")
        if len(ls) >= 2:
            out.append((ls[0], ls[1]))
        if len(out) >= max_pairs:
            break
    return out


def next_token_examples(tok, pairs, per_sent, seed, max_len=40):
    """Teacher-forced next-token examples: X[i] = [source ids ; decoder prefix] (padding = -1), y[i] = the next reference token."""
    g = torch.Generator().manual_seed(seed); start = tok.pad_token_id   # Marian: decoder_start_token_id == pad
    rows, ys = [], []
    for s, t in pairs:
        src = tok(s)["input_ids"]; tgt = tok(text_target=t)["input_ids"]
        if len(src) > max_len or len(tgt) > max_len:
            continue
        for p in torch.randperm(len(tgt), generator=g)[:per_sent].tolist():
            dec = [start] + tgt[:p]
            x = torch.full((2, max_len + 1), -1, dtype=torch.long)
            x[0, :len(src)] = torch.tensor(src); x[1, :len(dec)] = torch.tensor(dec)
            rows.append(x); ys.append(tgt[p])
    return torch.stack(rows), torch.tensor(ys)


def build_opus(download=True):
    from transformers import MarianConfig, MarianTokenizer
    fetch_opus(download)
    good = os.path.join(src_root(), "opus_good"); bad = os.path.join(src_root(), "opus_bad")
    tok = MarianTokenizer.from_pretrained(good)
    cfg = MarianConfig.from_pretrained(good).to_dict()
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("transformers_version", "architectures")}
    arch = {"arch": "marian_next_token", "config": cfg}

    def load(p):
        m = build_model(arch); sd = torch.load(p, map_location="cpu")
        miss = m.m.load_state_dict(sd, strict=False); assert not miss.unexpected_keys, miss.unexpected_keys
        return m.eval()
    clean, faulty = load(os.path.join(good, "pytorch_model.bin")), load(os.path.join(bad, "pytorch_model.bin"))
    bench = os.path.join(good, "bench")
    Xte, yte = next_token_examples(tok, read_compare(os.path.join(bench, "tatoeba-test-v2021-08-07.eng-tur.compare"), 400), 3, 1)
    Xp, yp = next_token_examples(tok, read_compare(os.path.join(bench, "flores101-dev.eng-tur.compare"), 1000), 2, 2)
    Xp, yp = Xp[:2000], yp[:2000]
    comp = {"name": "opus_lm_head", "fault_family": "conversion_error", "classes": None, "pattern": "one whole tensor wrong (should be tied)",
            "symptom": "after upgrading the model-loading library, the English->Turkish translations became gibberish",
            "symptom_told": "a buggy format-conversion script stored a wrong value for one tensor; the translations are gibberish",
            "evidence": EVIDENCE["opus_lm_head"], "touched": ["m.lm_head.weight"]}
    note = {"n_classes": cfg["vocab_size"],
            "input_note": ("X is a LongTensor [B, 2, L]: X[:,0] = source token ids, X[:,1] = decoder input ids starting with the decoder "
                           f"start token {tok.pad_token_id}; padding positions hold -1. The model returns logits for the NEXT target token "
                           "after the last decoder position (shape [B, vocab]); y is that next reference token. "
                           f"eos id {tok.eos_token_id}, unk id {tok.unk_token_id}"),
            "task_note": "English->Turkish neural machine translation (MarianMT transformer, a public pretrained model), scored by next-token accuracy"}
    tid = write_task("real_opus_en_tr__lm_head", faulty, clean, arch, Xp, yp, Xte, yte, comp,
                    {"source": "published checkpoint with a fault", "source_file": f"{OPUS_REPO}@{OPUS_BAD[0][:10]} vs @{OPUS_GOOD[0][:10]}",
                     "source_url": f"https://huggingface.co/{OPUS_REPO}", "source_sha256": {"faulty": OPUS_BAD[1], "reference": OPUS_GOOD[1]}},
                     note, "opus-mt-en-tr", "seq2seq", metric_name="next_token_accuracy")
    return [tid]


def main(what="all", download=True, score=True):
    written = []
    if what in ("cifar", "all"):
        written += build_cifar(download)
    if what in ("opus", "all"):
        written += build_opus(download)
    if score:
        from .package import base_scores
        for tid in written:
            base_scores(os.path.join(paths.tasks_root(), tid))
    from .package import write_index
    write_index()
    print("deployment tasks:", written, flush=True)
    return written
