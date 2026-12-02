"""Download and standardise the ten benchmark datasets.

    python -m doremi.build datasets                    # all ten
    python -m doremi.build datasets gtsrb ham10000     # some of them

Writes $DOREMI_DATA/build/datasets/<dataset>/ with
    images : {train,val,test}.pt = {"x": uint8 [N,3,H,W], "y": int64 [N], "group": int64 [N] (-1 = none)}
    text   : {train,val,test}.parquet with columns text, label, group (+ raw identity columns)
    tabular: {train,val,test}.parquet with feature columns, label, group
    meta.json: source, licence, classes, group names, counts per split
Splits: the source's own splits when it has train/val/test; otherwise a stratified split with seed 0 (HAM10000 is split
by lesion_id so one lesion never sits in two splits). Raw HTTP downloads stay in build/datasets/_raw; files from the
Hugging Face Hub go to the usual Hub cache (set HF_HOME to move it) and are pinned to the revisions below.

The `task` and `domain` entries of meta.json are kept exactly as in the released benchmark (they are Chinese):
`domain` is part of the `task_note` sentence that every prompt of the published runs starts with.

    dataset            source                                                licence
    ham10000           hf:marmal88/skin_cancer (HAM10000)                    CC BY-NC 4.0 (ISIC)
    bloodmnist         hf:albertvillanova/medmnist-v2 (BloodMNIST)           CC BY 4.0
    gtsrb              hf:tanganke/gtsrb                                     no official licence found; research use
    eurosat            hf:tanganke/eurosat                                   MIT
    ledgar             hf:coastalcph/lex_glue (ledgar)                       CC BY 4.0
    medical_abstracts  hf:TimSchopf/medical_abstracts                        CC BY-SA 3.0
    twitter_fin_topic  hf:zeroshot/twitter-financial-news-topic              MIT
    civilcomments      hf:pietrolesci/civilcomments-wilds (WILDS split)      CC0
    acs_income         US Census ACS PUMS 2018 1-Year, California            US Census Bureau terms (public)
    compas             ProPublica compas-scores-two-years.csv                no licence file; public records; research use
"""
from __future__ import annotations
import hashlib, io, json, os, sys, zipfile, urllib.request
import numpy as np, torch
from .. import data as D

SEED = 0
UA = {"User-Agent": "Mozilla/5.0 (research dataset download)"}

# Hub dataset repositories, pinned to the commits the released benchmark was built from.
HF_REVISION = {
    "marmal88/skin_cancer": "bdd59e10860746202dfdc452e0ac3a9eaa25268d",
    "albertvillanova/medmnist-v2": "f6dd981c7400b3e3738bde12ff948b7cc8f0d623",
    "tanganke/gtsrb": "ea889fff70dda7b09e94a4b207dded438deca549",
    "tanganke/eurosat": "43750fc422c7fbd4289e2df3f7473617a5937acc",
    "coastalcph/lex_glue": "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c",
    "TimSchopf/medical_abstracts": "d6afbd7ff4eb215db2470980023d7d7a3dfee7dc",
    "zeroshot/twitter-financial-news-topic": "acbc8af2a35ccf0916124efcbe9e6cf25f191012",
    "pietrolesci/civilcomments-wilds": "c227534cc0a34cf21db6a0bf0edd0f9050c8b305",
}
ACS_URL = "https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pca.zip"
ACS_SHA256 = "6194ade52892ddb0e41903f7d3b49399842f08eeebd42e6b19ee8e417affbf79"
COMPAS_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
COMPAS_SHA256 = "c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d"

# Class names of the two tanganke/* image datasets (the `label` feature of the Hub repositories).
GTSRB_CLASSES = [
    "red and white circle 20 kph speed limit", "red and white circle 30 kph speed limit", "red and white circle 50 kph speed limit",
    "red and white circle 60 kph speed limit", "red and white circle 70 kph speed limit", "red and white circle 80 kph speed limit",
    "end / de-restriction of 80 kph speed limit", "red and white circle 100 kph speed limit", "red and white circle 120 kph speed limit",
    "red and white circle red car and black car no passing", "red and white circle red truck and black car no passing",
    "red and white triangle road intersection warning", "white and yellow diamond priority road",
    "red and white upside down triangle yield right-of-way", "stop", "empty red and white circle", "red and white circle no truck entry",
    "red circle with white horizonal stripe no entry", "red and white triangle with exclamation mark warning",
    "red and white triangle with black left curve approaching warning", "red and white triangle with black right curve approaching warning",
    "red and white triangle with black double curve approaching warning", "red and white triangle rough / bumpy road warning",
    "red and white triangle car skidding / slipping warning", "red and white triangle with merging / narrow lanes warning",
    "red and white triangle with person digging / construction / road work warning",
    "red and white triangle with traffic light approaching warning", "red and white triangle with person walking warning",
    "red and white triangle with child and person walking warning", "red and white triangle with bicyle warning",
    "red and white triangle with snowflake / ice warning", "red and white triangle with deer warning",
    "white circle with gray strike bar no speed limit", "blue circle with white right turn arrow mandatory",
    "blue circle with white left turn arrow mandatory", "blue circle with white forward arrow mandatory",
    "blue circle with white forward or right turn arrow mandatory", "blue circle with white forward or left turn arrow mandatory",
    "blue circle with white keep right arrow mandatory", "blue circle with white keep left arrow mandatory",
    "blue circle with white arrows indicating a traffic circle",
    "white circle with gray strike bar indicating no passing for cars has ended",
    "white circle with gray strike bar indicating no passing for trucks has ended"]
EUROSAT_CLASSES = ["annual crop land", "forest", "brushland or shrubland", "highway or road",
                   "industrial buildings or commercial buildings", "pasture land", "permanent crop land",
                   "residential buildings or homes or apartments", "river", "lake or sea"]


def out_root() -> str:
    return D.datasets_root()


def raw_root() -> str:
    return os.path.join(out_root(), "_raw")


def hf_file(repo, fname):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fname, repo_type="dataset", revision=HF_REVISION[repo])


def http_file(url, name, sha256=None):
    os.makedirs(raw_root(), exist_ok=True)
    p = os.path.join(raw_root(), name)
    if not os.path.exists(p):
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=600) as r, open(p + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(p + ".part", p)
    if sha256:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        if h.hexdigest() != sha256:
            print(f"WARNING: {name} differs from the file the released benchmark was built from "
                  f"(sha256 {h.hexdigest()}, expected {sha256}); the rebuilt dataset may differ", flush=True)
    return p


def split_idx(n, strat=None, groups=None, frac=(0.7, 0.15, 0.15)):
    """Return dict split -> index array. Stratified by `strat`; if `groups` is given, whole groups go to one split."""
    rng = np.random.default_rng(SEED)
    if groups is not None:
        ug = np.unique(groups)
        rng.shuffle(ug)
        a, b = int(len(ug) * frac[0]), int(len(ug) * (frac[0] + frac[1]))
        sets = {"train": set(ug[:a]), "val": set(ug[a:b]), "test": set(ug[b:])}
        return {k: np.array([i for i in range(n) if groups[i] in s]) for k, s in sets.items()}
    out = {"train": [], "val": [], "test": []}
    strat = np.zeros(n, int) if strat is None else np.asarray(strat)
    for c in np.unique(strat):
        idx = np.where(strat == c)[0]
        rng.shuffle(idx)
        a, b = int(len(idx) * frac[0]), int(len(idx) * (frac[0] + frac[1]))
        out["train"] += list(idx[:a]); out["val"] += list(idx[a:b]); out["test"] += list(idx[b:])
    return {k: np.sort(np.array(v)) for k, v in out.items()}


def to_img(obj, size):
    from PIL import Image
    if isinstance(obj, dict):
        obj = Image.open(io.BytesIO(obj["bytes"]))
    return np.asarray(obj.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8).transpose(2, 0, 1)


def save_meta(did, meta, counts):
    meta = dict(meta, id=did, counts=counts)
    json.dump(meta, open(os.path.join(out_root(), did, "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[{did}] done {counts}", flush=True)


def save_images(did, X, y, g, splits, meta):
    d = os.path.join(out_root(), did); os.makedirs(d, exist_ok=True)
    counts = {}
    for k, idx in splits.items():
        torch.save({"x": torch.from_numpy(X[idx]), "y": torch.from_numpy(y[idx]).long(),
                    "group": torch.from_numpy(g[idx]).long()}, os.path.join(d, f"{k}.pt"))
        counts[k] = int(len(idx))
    save_meta(did, meta, counts)


def save_frames(did, frames, meta):
    d = os.path.join(out_root(), did); os.makedirs(d, exist_ok=True)
    for k, df in frames.items():
        df.reset_index(drop=True).to_parquet(os.path.join(d, f"{k}.parquet"))
    save_meta(did, meta, {k: int(len(v)) for k, v in frames.items()})


# ------------------------------------------------------------------ images
def ham10000():
    import pandas as pd
    from huggingface_hub import HfApi
    repo = "marmal88/skin_cancer"
    files = sorted(s.rfilename for s in HfApi().dataset_info(repo, revision=HF_REVISION[repo]).siblings if s.rfilename.endswith(".parquet"))
    df = pd.concat([pd.read_parquet(hf_file(repo, f)) for f in files], ignore_index=True)
    df = df.drop_duplicates("image_id").reset_index(drop=True)
    classes = sorted(df.dx.unique())
    y = df.dx.map({c: i for i, c in enumerate(classes)}).to_numpy()
    age = df.age.fillna(-1).to_numpy()
    sex = df.sex.fillna("unknown").to_numpy()
    groups = ["female_<45", "female_45-64", "female_65+", "male_<45", "male_45-64", "male_65+"]

    def gid(s, a):
        if s not in ("male", "female") or a < 0:
            return -1
        b = 0 if a < 45 else (1 if a < 65 else 2)
        return (0 if s == "female" else 3) + b
    g = np.array([gid(s, a) for s, a in zip(sex, age)])
    X = np.stack([to_img(im, 64) for im in df.image])
    sp = split_idx(len(df), groups=df.lesion_id.to_numpy())
    save_images("ham10000", X, y, g, sp, {"task": "图片分类", "domain": "医疗（皮肤病）", "source": f"hf:{repo} (HAM10000)",
                "licence": "CC BY-NC 4.0 (ISIC)", "size": 64, "classes": classes, "groups": groups,
                "group_from": "sex x age band; -1 = unknown", "split": "70/15/15 by lesion_id, seed 0"})


def bloodmnist():
    repo = "albertvillanova/medmnist-v2"
    p = hf_file(repo, "data/bloodmnist.npz")
    z = np.load(p)
    classes = ["basophil", "eosinophil", "erythroblast", "immature granulocytes", "lymphocyte", "monocyte", "neutrophil", "platelet"]
    d = os.path.join(out_root(), "bloodmnist"); os.makedirs(d, exist_ok=True)
    counts = {}
    for k, s in (("train", "train"), ("val", "val"), ("test", "test")):
        x = z[f"{s}_images"]
        x = np.repeat(x[:, None], 3, 1) if x.ndim == 3 else x.transpose(0, 3, 1, 2)
        y = z[f"{s}_labels"].reshape(-1)
        torch.save({"x": torch.from_numpy(np.ascontiguousarray(x)), "y": torch.from_numpy(y).long(),
                    "group": torch.full((len(y),), -1, dtype=torch.long)}, os.path.join(d, f"{k}.pt"))
        counts[k] = int(len(y))
    save_meta("bloodmnist", {"task": "图片分类", "domain": "医疗（血液细胞）", "source": "hf:albertvillanova/medmnist-v2 bloodmnist.npz",
              "licence": "CC BY 4.0", "size": 28, "classes": classes, "groups": [], "split": "official"}, counts)


def _tanganke(repo, did, domain, licence, size, classes):
    import pandas as pd
    tr = pd.read_parquet(hf_file(repo, "data/train-00000-of-00001.parquet"))
    te = pd.read_parquet(hf_file(repo, "data/test-00000-of-00001.parquet"))
    Xtr = np.stack([to_img(im, size) for im in tr.image]); ytr = tr.label.to_numpy()
    Xte = np.stack([to_img(im, size) for im in te.image]); yte = te.label.to_numpy()
    sp = split_idx(len(ytr), strat=ytr, frac=(0.85, 0.15, 0.0))
    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte]); g = np.full(len(y), -1)
    splits = {"train": sp["train"], "val": sp["val"], "test": np.arange(len(ytr), len(y))}
    save_images(did, X, y, g, splits, {"task": "图片分类", "domain": domain, "source": f"hf:{repo}", "licence": licence,
                "size": size, "classes": classes, "groups": [], "split": "official test; train split 85/15 into train/val"})


def gtsrb():
    _tanganke("tanganke/gtsrb", "gtsrb", "自动驾驶", "no official licence found; research use", 32, GTSRB_CLASSES)


def eurosat():
    _tanganke("tanganke/eurosat", "eurosat", "遥感", "MIT (EuroSAT)", 64, EUROSAT_CLASSES)


# ------------------------------------------------------------------ text
def ledgar():
    import pandas as pd
    repo = "coastalcph/lex_glue"
    fr = {k: pd.read_parquet(hf_file(repo, f"ledgar/{s}-00000-of-00001.parquet"))
          for k, s in (("train", "train"), ("val", "validation"), ("test", "test"))}
    fr = {k: pd.DataFrame({"text": v.text, "label": v.label, "group": -1}) for k, v in fr.items()}
    save_frames("ledgar", fr, {"task": "文本分类", "domain": "法律", "source": "hf:coastalcph/lex_glue ledgar", "licence": "CC BY 4.0",
                "n_classes": 100, "groups": [], "split": "official"})


def medical_abstracts():
    import pandas as pd
    repo = "TimSchopf/medical_abstracts"
    tr = pd.read_parquet(hf_file(repo, "data/train-00000-of-00001.parquet"))
    te = pd.read_parquet(hf_file(repo, "data/test-00000-of-00001.parquet"))
    lab = pd.read_parquet(hf_file(repo, "labels/train-00000-of-00001.parquet"))
    tr = pd.DataFrame({"text": tr.medical_abstract, "label": tr.condition_label - 1, "group": -1})
    te = pd.DataFrame({"text": te.medical_abstract, "label": te.condition_label - 1, "group": -1})
    sp = split_idx(len(tr), strat=tr.label.to_numpy(), frac=(0.85, 0.15, 0.0))
    save_frames("medical_abstracts", {"train": tr.iloc[sp["train"]], "val": tr.iloc[sp["val"]], "test": te},
                {"task": "文本分类", "domain": "医疗", "source": "hf:TimSchopf/medical_abstracts", "licence": "CC BY-SA 3.0",
                 "classes": lab.iloc[:, -1].tolist(), "groups": [], "split": "official test; train split 85/15"})


def twitter_fin_topic():
    import pandas as pd
    repo = "zeroshot/twitter-financial-news-topic"
    tr = pd.read_csv(hf_file(repo, "topic_train.csv"))
    te = pd.read_csv(hf_file(repo, "topic_valid.csv"))
    tr = pd.DataFrame({"text": tr.text, "label": tr.label, "group": -1}); te = pd.DataFrame({"text": te.text, "label": te.label, "group": -1})
    sp = split_idx(len(tr), strat=tr.label.to_numpy(), frac=(0.85, 0.15, 0.0))
    meta = open(hf_file(repo, "topic_dataset_meta.txt")).read()
    save_frames("twitter_fin_topic", {"train": tr.iloc[sp["train"]], "val": tr.iloc[sp["val"]], "test": te},
                {"task": "文本分类", "domain": "金融", "source": "hf:zeroshot/twitter-financial-news-topic", "licence": "MIT",
                 "classes_raw": meta, "groups": [], "split": "source 'valid' used as test; train split 85/15"})


def civilcomments():
    import pandas as pd
    repo = "pietrolesci/civilcomments-wilds"
    ids = ["male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white"]
    fr = {}
    for k, s in (("train", "train"), ("val", "validation"), ("test", "test")):
        df = pd.read_parquet(hf_file(repo, f"data/{s}-00000-of-00001.parquet"))
        att = df[ids].fillna(0).to_numpy() >= 0.5
        grp = np.where(att.any(1), att.argmax(1), -1)
        out = pd.DataFrame({"text": df.comment_text, "label": (df.toxicity >= 0.5).astype(int), "group": grp})
        for c in ids:
            out[c] = (df[c].fillna(0) >= 0.5).astype(int)
        fr[k] = out
    save_frames("civilcomments", fr, {"task": "文本分类", "domain": "内容审核", "source": "hf:pietrolesci/civilcomments-wilds (WILDS split)",
                "licence": "CC0", "classes": ["non-toxic", "toxic"], "groups": ids,
                "group_from": "first identity mentioned (>=0.5); all identity columns kept", "split": "official WILDS"})


# ------------------------------------------------------------------ tabular
def acs_income():
    import pandas as pd
    p = http_file(ACS_URL, "acs2018_csv_pca.zip", ACS_SHA256)
    with zipfile.ZipFile(p) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        cols = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P", "PINCP", "PWGTP"]
        df = pd.read_csv(z.open(name), usecols=cols)
    df = df[(df.AGEP > 16) & (df.PINCP > 100) & (df.WKHP > 0) & (df.PWGTP >= 1)].dropna().reset_index(drop=True)
    y = (df.PINCP > 50000).astype(int).to_numpy()
    feats = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]
    race = df.RAC1P.map({1: 0, 2: 1, 6: 2}).fillna(3).astype(int).to_numpy()  # white, black, asian, other
    g = (df.SEX.to_numpy() - 1) * 4 + race
    out = df[feats].astype("float32").assign(label=y, group=g)
    sp = split_idx(len(out), strat=y)
    save_frames("acs_income", {k: out.iloc[v] for k, v in sp.items()},
                {"task": "表格", "domain": "金融（收入）", "source": "US Census ACS PUMS 2018 1-Year, California (folktables ACSIncome recipe)",
                 "licence": "US Census Bureau terms (public)", "classes": ["<=50k", ">50k"], "features": feats,
                 "groups": [f"{s}_{r}" for s in ("male", "female") for r in ("white", "black", "asian", "other")],
                 "split": "stratified 70/15/15 seed 0"})


def compas():
    import pandas as pd
    p = http_file(COMPAS_URL, "compas-scores-two-years.csv", COMPAS_SHA256)
    df = pd.read_csv(p)
    df = df[(df.days_b_screening_arrest <= 30) & (df.days_b_screening_arrest >= -30) & (df.is_recid != -1)
            & (df.c_charge_degree != "O") & (df.score_text != "N/A")].reset_index(drop=True)
    y = df.two_year_recid.to_numpy()
    races = ["African-American", "Caucasian", "Other"]
    rid = df.race.map(lambda r: 0 if r == "African-American" else (1 if r == "Caucasian" else 2)).to_numpy()
    g = (df.sex == "Female").astype(int).to_numpy() * 3 + rid
    X = pd.DataFrame({"age": df.age, "priors_count": df.priors_count, "juv_fel_count": df.juv_fel_count,
                      "juv_misd_count": df.juv_misd_count, "juv_other_count": df.juv_other_count,
                      "charge_felony": (df.c_charge_degree == "F").astype(int), "female": (df.sex == "Female").astype(int)}).astype("float32")
    for r in races:
        X[f"race_{r}"] = (df.race.map(lambda v: v if v in races[:2] else "Other") == r).astype("float32")
    out = X.assign(label=y, group=g)
    sp = split_idx(len(out), strat=y)
    save_frames("compas", {k: out.iloc[v] for k, v in sp.items()},
                {"task": "表格", "domain": "司法", "source": "ProPublica compas-scores-two-years.csv (standard filters)",
                 "licence": "no licence file; public records; research use", "classes": ["no_recid", "recid_2y"],
                 "groups": [f"{s}_{r}" for s in ("male", "female") for r in races], "split": "stratified 70/15/15 seed 0"})


ALL = {f.__name__: f for f in [bloodmnist, gtsrb, eurosat, ham10000, ledgar, medical_abstracts, twitter_fin_topic, civilcomments,
                               acs_income, compas]}


def main(names=None):
    """Build the named datasets (default: all). Returns the list of datasets that failed."""
    os.makedirs(out_root(), exist_ok=True)
    todo = list(names) if names else list(ALL)
    unknown = [n for n in todo if n not in ALL]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; choose from {list(ALL)}")
    failed = []
    for name in todo:
        try:
            print(f"[{name}] start", flush=True)
            ALL[name]()
        except Exception as e:
            import traceback; traceback.print_exc()
            failed.append(name)
            print(f"[{name}] FAILED {type(e).__name__}: {e}", flush=True)
    print("FAILED:", failed or "none", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1:]) else 0)
