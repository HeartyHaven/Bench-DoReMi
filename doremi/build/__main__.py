"""Command line of the construction pipeline: python -m doremi.build <step> [options]   (see `--help` of each step)."""
from __future__ import annotations
import argparse, sys

STEPS = ("datasets", "train-clean", "poison", "train-faulty", "bank", "package", "extra", "deployment", "small-mlp", "index")


def _csv(s):
    return [x for x in (s or "").split(",") if x]


def parser():
    ap = argparse.ArgumentParser(prog="python -m doremi.build", description="Rebuild the benchmark from public sources. "
                                 "Everything is written below $DOREMI_DATA (default: <repo>/data).")
    sub = ap.add_subparsers(dest="step", required=True, metavar="step")

    p = sub.add_parser("datasets", help="download and standardise the datasets -> build/datasets/")
    p.add_argument("names", nargs="*", help="dataset ids (default: all ten)")

    p = sub.add_parser("train-clean", help="train the clean model of each dataset -> build/models/<dataset>/clean/")
    p.add_argument("names", nargs="*", help="dataset ids (default: all ten)")
    p.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline (written to smoke-<name>/)")
    p.add_argument("--name", help="output sub-directory (default: clean)")

    p = sub.add_parser("poison", help="build the fault specs -> build/poison/<task>/ (needs the clean models)")
    p.add_argument("names", nargs="*", help="dataset ids (default: all)")
    p.add_argument("--fault", default="", help="comma-separated fault names (default: all five)")
    p.add_argument("--tids", help="file with the task ids to build, whitespace-separated")

    p = sub.add_parser("train-faulty", help="train the faulty model of every fault spec -> build/models/<dataset>/<task>/")
    p.add_argument("--tid", help="train this one fault in the current process")
    p.add_argument("--scratch", action="store_true", help="with --tid: train from scratch on the corrupted data (default for class_missing)")
    p.add_argument("--update", action="store_true", help="with --tid: update the clean model on the corrupted data (default for the other faults)")
    p.add_argument("--name", help="with --tid: output sub-directory (default: the task id)")
    p.add_argument("--plan", action="store_true", help="print the shard assignment and exit")
    p.add_argument("--workers", type=int, default=4, help="with --plan: number of shards")
    p.add_argument("--shard", default="0/1", help="i/n: run shard i of n (default 0/1 = everything)")
    p.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES of the worker processes")
    p.add_argument("--exclude", default="", help="comma-separated dataset ids to leave out")

    sub.add_parser("bank", help="selection funnel over the trained faults -> build/models/bank_report.json")

    p = sub.add_parser("package", help="write the selected faults as tasks -> tasks/, eval_data/, clean/")
    p.add_argument("--only", default="", help="comma-separated task ids (default: the faults selected by `bank`)")
    p.add_argument("--no-score", action="store_true", help="do not score the untouched models (the scorer then does it on its first run)")

    p = sub.add_parser("extra", help="image tasks with their own designs (build, train, package)")
    p.add_argument("designs", nargs="*", help="design names (default: the three released tasks)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override entries of the design")
    p.add_argument("--explore", action="store_true", help="only train into build/extra/, do not install or package")
    p.add_argument("--no-package", action="store_true", help="install the spec and the model but do not write the task")
    p.add_argument("--no-score", action="store_true", help="do not score the untouched models (the scorer then does it on its first run)")

    p = sub.add_parser("deployment", help="deployment faults on public pretrained models -> tasks/real_*/")
    p.add_argument("what", nargs="?", default="all", choices=["cifar", "opus", "all"])
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading missing source files")
    p.add_argument("--no-score", action="store_true", help="do not score the untouched models (the scorer then does it on its first run)")

    p = sub.add_parser("small-mlp", help="small tabular MLPs with a backdoor -> tasks/backdoor-acs_income-h<width>-s<seed>/")
    p.add_argument("seed", nargs="?", type=int, help="seed (default: the networks used in the paper)")
    p.add_argument("widths", nargs="*", type=int, help="hidden widths to build for this seed")
    p.add_argument("--control", action="store_true", help="only write the healthy control clean-acs_income-h8-s0 from the existing width-8 task")
    p.add_argument("--no-score", action="store_true", help="do not score the untouched models (the scorer then does it on its first run)")

    sub.add_parser("index", help="list the task folders -> tasks.json (also done by package, extra, deployment and small-mlp)")

    p = sub.add_parser("all", help="every step in order: " + ", ".join(STEPS))
    p.add_argument("--skip", default="", help="comma-separated steps to leave out")
    p.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES of the faulty-model workers")
    return ap


def run(a):
    if a.step == "datasets":
        from . import datasets
        return 1 if datasets.main(a.names) else 0
    if a.step == "train-clean":
        from . import train, poison
        for did in (a.names or poison.DATASETS):
            train.train_clean(did, a.smoke, a.name)
        return 0
    if a.step == "poison":
        from . import poison
        poison.main(a.names, _csv(a.fault), open(a.tids).read().split() if a.tids else None)
        return 0
    if a.step == "train-faulty":
        from . import bank
        if a.tid:
            if a.scratch and a.update:
                raise SystemExit("--scratch and --update exclude each other")
            bank.train_one(a.tid, True if a.scratch else False if a.update else None, a.name)
            return 0
        if a.plan:
            bank.plan(a.workers); return 0
        return 1 if bank.run(a.shard, a.gpu, _csv(a.exclude)) else 0
    if a.step == "bank":
        from . import bank
        bank.report(); return 0
    if a.step == "package":
        from . import package
        package.main(_csv(a.only), score=not a.no_score); return 0
    if a.step == "extra":
        from . import extra_image_tasks
        extra_image_tasks.main(a.designs, a.set, a.explore, not a.no_package, not a.no_score); return 0
    if a.step == "deployment":
        from . import deployment
        deployment.main(a.what, not a.no_download, not a.no_score); return 0
    if a.step == "small-mlp":
        from . import small_mlp
        if (a.seed is None) != (not a.widths):
            raise SystemExit("give a seed and at least one width, or nothing for the networks used in the paper")
        small_mlp.main(a.seed, a.widths, score=not a.no_score, only_control=a.control); return 0
    if a.step == "index":
        from . import package
        package.write_index(); return 0
    if a.step == "all":
        skip = set(_csv(a.skip)); unknown = skip - set(STEPS)
        if unknown:
            raise SystemExit(f"unknown step(s) {sorted(unknown)}; choose from {list(STEPS)}")
        ap = parser()
        for step in STEPS:
            if step in skip:
                continue
            print(f"\n===== {step}", flush=True)
            rc = run(ap.parse_args([step] + (["--gpu", a.gpu] if step == "train-faulty" and a.gpu else [])))
            if rc:
                print(f"step {step} failed; stopping", flush=True); return rc
        return 0
    raise SystemExit(f"unknown step {a.step}")


def main(argv=None):
    return run(parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
