"""Evaluation harness: the only way results enter the leaderboard. Run from the repo root.

  python -m src.bench run <model>       cv + lodo -> results/<model>__<date>__<commit>.json (--jobs: folds in parallel)
  python -m src.bench leaderboard       latest clean run of each model, ranked by cv MAE (--all: every run)
  python -m src.bench compare <a> <b>   bootstrap over condition groups on cv
  python -m src.bench sealed <model>    final check with the OFFICIAL script on sealed cells (gated)
  python -m src.bench selftest          checks that src/protocol.py gives the official script's MAE

A model is src/models/<model>.py exposing `class Model` with fit / predict / save / load.
Models never see the splits: the bench decides what they train on and what they are tested on.
"""
import argparse
import getpass
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src import metrics, protocol

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BENCH_VERSION = 1
LODO_VETO = 1.05        # vetoed if its per-domain-average lodo MAE is >5% worse than the cv champion's
MAX_SEALED_OPENINGS = 2
CODE_PATHS = ["src", "splits.json", "submissions", "schema.json"]   # everything a run depends on
EVAL_FILES = ["splits.json", "schema.json", "evaluate_future_soh.py", "src/protocol.py", "src/metrics.py",
              "src/bench.py"]   # any change to these invalidates older results
# Frozen before any model is imported: training cannot change the environment prediction runs in.
ENV = dict(os.environ)

SHIM = '''import sys
from pathlib import Path
sys.path.insert(0, {root!r})
from src.models.{name} import Model
HERE = Path(__file__).resolve().parent

def load_model():
    return Model.load(HERE / "model")

def predict(model, history_df, target_efc):
    return model.predict(history_df, target_efc)
'''


# ---------------------------------------------------------------- helpers
def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def code_state():
    """Clean = everything a run depends on is committed, untracked files included. Fails closed."""
    commit = git("rev-parse", "--short", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
    return {
        "commit": commit or "nogit",
        "dirty": commit is None or status is None or bool(status),
        "author": git("config", "user.name") or getpass.getuser(),
    }


def eval_fingerprint():
    """Hash of everything that defines a score; results with another fingerprint are not comparable.
    Line endings are normalised so every teammate's checkout gives the same hash."""
    h = hashlib.sha256()
    for f in EVAL_FILES:
        h.update((ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def write_json(path, obj):
    """Atomic write: a crash never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_data():
    """train.parquet + splits.json, after checking the data fingerprint and the splits' consistency."""
    splits = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
    data = ROOT / "train.parquet"
    if hashlib.sha256(data.read_bytes()).hexdigest() != splits["data_sha256"]:
        sys.exit("train.parquet differs from the one splits.json was built on: get the organizers' file.")
    df = pd.read_parquet(data)
    domain = df.groupby("cell_id")["domain_id"].first()
    sealed = set(splits["sealed"])
    pool = set(domain.index) - sealed
    bad = lambda why: sys.exit(f"splits.json is inconsistent: {why}.")
    if not sealed <= set(domain.index) or set(splits["groups"]) != set(domain.index):
        bad("unknown cell ids")
    for paradigm in ["cv", "lodo"]:
        val = [c for cells in splits[paradigm].values() for c in cells]
        if len(val) != len(set(val)) or set(val) != pool:
            bad(f"every non-sealed cell must be validated exactly once in {paradigm}")
    for d, cells in splits["lodo"].items():
        if set(cells) != set(domain.index[domain == d]) - sealed:
            bad(f"lodo fold {d} must hold exactly the non-sealed cells of that domain")
    where = {}
    for part, cells in [*splits["cv"].items(), ("<sealed>", splits["sealed"])]:
        for c in cells:
            where.setdefault(splits["groups"][c], set()).add(part)
    if any(len(parts) > 1 for parts in where.values()):
        bad("a condition group spans several folds")
    return df, splits


def load_model_class(name):
    return importlib.import_module(f"src.models.{name}").Model


def fit_and_evaluate(name, train_df, test_df):
    """Fit here, then predict in a FRESH process from the saved artifact, like the official worker:
    nothing from training survives except what save() wrote."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        start = perf_counter()
        load_model_class(name)().fit(train_df.copy()).save(tmp / "model")
        fit_s = perf_counter() - start
        test_df.to_parquet(tmp / "test.parquet")
        subprocess.run([sys.executable, "-m", "src.bench", "predict-worker", name, str(tmp)], cwd=ROOT, check=True,
                       env=ENV)
        pairs = pd.read_parquet(tmp / "pairs.parquet")
        predict_s = json.loads((tmp / "seconds.json").read_text(encoding="utf-8"))
    return pairs, fit_s, predict_s


def runs(name=None, clean_only=True):
    """Results comparable with the current bench version and evaluation fingerprint."""
    sha, out = eval_fingerprint(), []
    for path in sorted(RESULTS.glob("*.json")):
        if path.name == "sealed_log.json":
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        if (name is None or r["model"] == name) and (not clean_only or not r["dirty"]) \
                and r["bench_version"] == BENCH_VERSION and r.get("eval_sha256") == sha:
            out.append(r)
    return out


def latest(name, clean_only=True):
    found = runs(name, clean_only)
    return max(found, key=lambda r: r["date"]) if found else None


def lodo_score(r):
    """Average of the per-domain lodo MAEs, so the two small domains weigh as much as the big one."""
    return float(np.mean(list(r["lodo"]["mae_by_domain"].values())))


# ---------------------------------------------------------------- commands
def cmd_run(args):
    df, splits = load_data()
    load_model_class(args.model)      # fail fast if the model does not import
    state = code_state()
    if state["dirty"]:
        print("WARNING: uncommitted changes -> this run is marked dirty and hidden from the leaderboard.")
    domain = df.groupby("cell_id")["domain_id"].first()

    result = {"model": args.model, **state, "date": datetime.now().isoformat(timespec="seconds"),
              "bench_version": BENCH_VERSION, "data_sha256": splits["data_sha256"],
              "eval_sha256": eval_fingerprint()}
    # Every fold runs in its own fresh processes (fit, then predict), args.jobs at a time,
    # the folds with the most validation cells first.
    jobs = sorted(((p, f) for p in ["cv", "lodo"] for f in splits[p]), key=lambda j: -len(splits[j[0]][j[1]]))
    start = perf_counter()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as executor:
        def run_fold(job):
            out = Path(tmp) / "__".join(job)
            out.mkdir()
            subprocess.run([sys.executable, "-m", "src.bench", "fold-worker", args.model, *job, str(out)],
                           cwd=ROOT, check=True, env=ENV)
            fit_s, predict_s = json.loads((out / "seconds.json").read_text(encoding="utf-8"))
            return pd.read_parquet(out / "pairs.parquet"), fit_s, predict_s
        done = dict(zip(jobs, executor.map(run_fold, jobs)))
    print(f"{len(jobs)} folds in {perf_counter() - start:.0f}s ({args.jobs} at a time)")

    all_pairs = []
    for paradigm in ["cv", "lodo"]:
        pairs, fit_s, predict_s = [], 0.0, 0.0
        for fold, val_cells in splits[paradigm].items():
            p, f, t = done[(paradigm, fold)]
            pairs.append(p.assign(fold=fold))
            fit_s, predict_s = fit_s + f, predict_s + t
            print(f"  {paradigm} {fold}: MAE {metrics.macro(p.assign(a=(p.y_pred - p.y_true).abs()), 'a'):.3f}"
                  f"  ({len(val_cells)} cells, fit {f:.1f}s, predict {t:.1f}s)")
        pairs = pd.concat(pairs, ignore_index=True)
        pairs["domain"] = pairs["cell_id"].map(domain)
        card = metrics.scorecard(pairs)
        result[paradigm] = {**card, "fit_seconds": fit_s, "predict_seconds": predict_s}
        all_pairs.append(pairs.assign(paradigm=paradigm))
        print(f"{paradigm.upper()}: MAE {card['mae']:.3f} | asym {card['asym_mae']:.3f} | bias {card['bias']:+.3f}"
              f" | by domain " + ", ".join(f"{d[-16:-12]} {v:.3f}" for d, v in card["mae_by_domain"].items()))
    print(f"LODO domain average (used by the veto): {lodo_score(result):.3f}")

    RESULTS.mkdir(exist_ok=True)
    stem = f"{args.model}__{result['date'].replace(':', '')}__{state['commit']}"
    (RESULTS / "oof").mkdir(exist_ok=True)
    pd.concat(all_pairs).to_parquet(RESULTS / "oof" / f"{stem}.parquet")   # local only (gitignored)
    if code_state() != state:
        result["dirty"] = True
        print("WARNING: code or commit changed during the run -> marked dirty.")
    write_json(RESULTS / f"{stem}.json", result)                         # published last, atomically
    print(f"-> results/{stem}.json")


def cmd_fold_worker(args):
    """Internal: one fold of `run` in a fresh process (fit here, predict in another fresh process)."""
    df, splits = load_data()
    pool = df[~df["cell_id"].isin(splits["sealed"])]       # sealed cells never reach a model
    is_val = pool["cell_id"].isin(splits[args.paradigm][args.fold])
    pairs, fit_s, predict_s = fit_and_evaluate(args.model, pool[~is_val], pool[is_val])
    pairs.to_parquet(Path(args.folder) / "pairs.parquet")
    (Path(args.folder) / "seconds.json").write_text(json.dumps([fit_s, predict_s]), encoding="utf-8")


def cmd_predict_worker(args):
    """Internal: fresh process that loads the saved model and runs the protocol (used by `run`)."""
    folder = Path(args.folder)
    model = load_model_class(args.model).load(folder / "model")
    pairs, seconds = protocol.evaluate(model, pd.read_parquet(folder / "test.parquet"))
    pairs.to_parquet(folder / "pairs.parquet")
    (folder / "seconds.json").write_text(json.dumps(seconds), encoding="utf-8")


def cmd_leaderboard(args):
    found = runs(clean_only=not args.all)
    if not args.all:
        found = [latest(n) for n in sorted({r["model"] for r in found})]
    if not found:
        sys.exit("No results yet (dirty runs are hidden; use --all to see them).")
    rows = []
    for r in found:
        row = {"model": r["model"], "cv_mae": r["cv"]["mae"], "lodo_avg": lodo_score(r),
               "cv_asym": r["cv"]["asym_mae"], "cv_bias": r["cv"]["bias"],
               "cv_rul80_efc": r["cv"]["rul80_mae_efc"]}
        row.update({f"lodo_{d[-16:-12]}": v for d, v in r["lodo"]["mae_by_domain"].items()})
        row.update({"predict_s": r["cv"]["predict_seconds"], "commit": r["commit"],
                    "dirty": r["dirty"], "author": r["author"], "date": r["date"][:16]})
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    table.index += 1
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(table.to_string())


def cmd_compare(args):
    a, b = latest(args.a, clean_only=False), latest(args.b, clean_only=False)
    if not (a and b):
        sys.exit("Both models need a run (python -m src.bench run <model>).")
    if a["dirty"] or b["dirty"]:
        print("note: comparing at least one dirty run (uncommitted code)")
    ca, cb = pd.Series(a["cv"]["per_cell_mae"]), pd.Series(b["cv"]["per_cell_mae"])
    if set(ca.index) != set(cb.index):
        sys.exit("The two runs were not scored on the same cells: rerun both on the current splits.")
    diff = ca - cb.reindex(ca.index)
    # Resample condition groups, not cells: replicate cells are not independent.
    all_groups = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))["groups"]
    groups = diff.groupby(pd.Series(all_groups).reindex(diff.index)).agg(["sum", "count"])
    idx = np.random.default_rng(0).integers(0, len(groups), size=(5000, len(groups)))
    boot = groups["sum"].values[idx].sum(axis=1) / groups["count"].values[idx].sum(axis=1)
    print(f"cv MAE: {args.a} {ca.mean():.3f} vs {args.b} {cb.mean():.3f} on {len(diff)} cells "
          f"({len(groups)} condition groups)")
    print(f"mean difference {diff.mean():+.3f} pts, 95% CI [{np.percentile(boot, 2.5):+.3f}, "
          f"{np.percentile(boot, 97.5):+.3f}]")
    print(f"{args.a} better than {args.b} in {100 * (boot < 0).mean():.1f}% of resamples "
          f"(call it better only above 90%)")


def cmd_sealed(args):
    df, splits = load_data()
    state = code_state()
    log_path = RESULTS / "sealed_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    on_head = [r for r in runs(args.model) if r["commit"] == state["commit"]]
    if state["dirty"] or not on_head:
        sys.exit("Gate: commit your code and run `python -m src.bench run <model>` on this commit first.")
    run = max(on_head, key=lambda r: r["date"])
    # The candidate competes with exactly this HEAD run; other models with their latest clean run.
    others = [latest(n) for n in sorted({r["model"] for r in runs()} - {args.model})]
    champion = min([run, *others], key=lambda r: (r["cv"]["mae"], r["model"]))
    if champion is not run and lodo_score(run) > LODO_VETO * lodo_score(champion):
        sys.exit(f"Gate: vetoed, lodo domain average {lodo_score(run):.3f} is >5% worse than the cv champion "
                 f"{champion['model']} ({lodo_score(champion):.3f}).")
    if len(log) >= MAX_SEALED_OPENINGS and not args.force:
        sys.exit(f"Gate: sealed already opened {len(log)} times. Agree with the team, then use --force.")

    # Reserve the opening BEFORE any score exists: a crash or Ctrl-C still consumes it.
    entry = {"model": args.model, **state, "date": datetime.now().isoformat(timespec="seconds"),
             "cv_mae": run["cv"]["mae"], "forced": args.force, "status": "started"}
    log.append(entry)
    RESULTS.mkdir(exist_ok=True)
    save_log = lambda: write_json(log_path, log)
    save_log()

    is_sealed = df["cell_id"].isin(splits["sealed"])
    tmp = Path(tempfile.mkdtemp(prefix="sealed_"))
    try:
        Model = load_model_class(args.model)
        Model().fit(df[~is_sealed].copy()).save(tmp / "model")
        (tmp / "submission.py").write_text(SHIM.format(root=str(ROOT), name=args.model), encoding="utf-8")
        (tmp / "data").mkdir()
        df[is_sealed].to_parquet(tmp / "data" / "test.parquet")
        shutil.copy(ROOT / "schema.json", tmp / "data" / "schema.json")
        evaluator = str(ROOT / "evaluate_future_soh.py")
        subprocess.run([sys.executable, evaluator, "--data-dir", str(tmp / "data"), "--report",
                        str(tmp / "report.json"), "--", sys.executable, evaluator, "--worker",
                        str(tmp / "submission.py")], check=True, env=ENV)
        report = json.loads((tmp / "report.json").read_text(encoding="utf-8"))
    except BaseException:
        entry["status"] = "failed"
        save_log()
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    entry.update(status="done", sealed_mae=report["mae_macro_cell_pts"])
    save_log()
    print(f"SEALED (official script): MAE {report['mae_macro_cell_pts']:.3f} vs cv {run['cv']['mae']:.3f}"
          f" | opening {len(log)}/{MAX_SEALED_OPENINGS}, logged in results/sealed_log.json")


def cmd_selftest(args):
    """Official mean_rate submission on cv fold_0 cells: official script vs our protocol."""
    df, splits = load_data()
    cells = df[df["cell_id"].isin(splits["cv"]["fold_0"])]
    folder = ROOT / "submissions" / "mean_rate"
    spec = importlib.util.spec_from_file_location("official_mean_rate", folder / "submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Official:
        def __init__(self):
            self.trained, self.fn = module.load_model(), module.predict

        def predict(self, history_df, target_efc):
            return self.fn(self.trained, history_df, target_efc)

    pairs, _ = protocol.evaluate(Official(), cells)
    ours = pairs.assign(a=(pairs.y_pred - pairs.y_true).abs()).groupby("cell_id")["a"].mean().mean()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cells.to_parquet(tmp / "test.parquet")
        shutil.copy(ROOT / "schema.json", tmp / "schema.json")
        evaluator = str(ROOT / "evaluate_future_soh.py")
        subprocess.run([sys.executable, evaluator, "--data-dir", str(tmp), "--report", str(tmp / "r.json"),
                        "--", sys.executable, evaluator, "--worker", str(folder / "submission.py")],
                       check=True, capture_output=True)
        official = json.loads((tmp / "r.json").read_text(encoding="utf-8"))["mae_macro_cell_pts"]
    ok = abs(ours - official) < 1e-9
    print(f"official script {official:.10f} | src/protocol.py {ours:.10f} -> {'OK' if ok else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("model")
    p.add_argument("--jobs", type=int, default=4, help="folds run in parallel (default 4)")
    sub.add_parser("leaderboard").add_argument("--all", action="store_true")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("sealed")
    p.add_argument("model")
    p.add_argument("--force", action="store_true")
    sub.add_parser("selftest")
    p = sub.add_parser("fold-worker")      # internal, used by `run`
    for name in ["model", "paradigm", "fold", "folder"]:
        p.add_argument(name)
    p = sub.add_parser("predict-worker")   # internal, used by `run`
    p.add_argument("model")
    p.add_argument("folder")
    args = parser.parse_args()
    {"run": cmd_run, "leaderboard": cmd_leaderboard, "compare": cmd_compare, "sealed": cmd_sealed,
     "selftest": cmd_selftest, "fold-worker": cmd_fold_worker,
     "predict-worker": cmd_predict_worker}[args.command](args)


if __name__ == "__main__":
    main()
