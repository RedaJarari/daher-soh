"""Run the bench on several models, one after another, with a progress bar.

    python -m src.run_all gru_delta gru_abs gru_clip gru_pinn xlstm_delta      # --jobs N (default 4)

For each model it runs exactly `python -m src.bench run <model> --jobs N` (same results, same files) and
shows how many of the 8 folds (5 cv + 3 lodo) are finished, the elapsed time and a rough time left.
When a model is done, the bench's summary (MAE per fold, CV, LODO) is printed under its bar.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from src.bench import ROOT

FOLDS = 8                                                     # 5 cv + 3 lodo
SHOW = ("WARNING", "  cv", "  lodo", "CV:", "LODO", "->")     # bench output lines kept in the summary
WIDTH = 30


def clock(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def run(model, rank, n, jobs):
    """One `bench run`, with a live bar. Returns its exit code."""
    with tempfile.TemporaryDirectory() as tmp:
        # The bench writes each finished fold to <its temp dir>/<paradigm>__<fold>/seconds.json. With TMPDIR
        # pointing here, counting those files gives the progress without changing the bench.
        proc = subprocess.Popen([sys.executable, "-m", "src.bench", "run", model, "--jobs", str(jobs)],
                                cwd=ROOT, env={**os.environ, "TMPDIR": tmp}, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lines = []
        reader = threading.Thread(target=lambda: lines.extend(proc.stdout))
        reader.start()
        start = time.time()
        while proc.poll() is None:
            done = sum(1 for _ in Path(tmp).glob("*/*__*/seconds.json"))
            elapsed = time.time() - start
            left = f"~{clock(elapsed / done * (FOLDS - done))} left" if done else "first folds running"
            filled = round(WIDTH * done / FOLDS)
            print(f"\r[{rank}/{n}] {model:13s} {'█' * filled}{'░' * (WIDTH - filled)} {done}/{FOLDS} folds  "
                  f"{clock(elapsed)}  {left}    ", end="", flush=True)
            time.sleep(2)
        reader.join()
    status = "done" if proc.returncode == 0 else "FAILED"
    print(f"\r[{rank}/{n}] {model:13s} {'█' * WIDTH} {status} in {clock(time.time() - start)}{' ' * 25}")
    print("".join(line for line in lines if line.startswith(SHOW)) if proc.returncode == 0 else "".join(lines[-30:]))
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--jobs", type=int, default=4, help="folds run in parallel (default 4)")
    args = parser.parse_args()
    start, failed = time.time(), []
    try:
        for rank, model in enumerate(args.models, 1):
            if run(model, rank, len(args.models), args.jobs):
                failed.append(model)
    except KeyboardInterrupt:
        sys.exit("\nInterrupted: the model in progress is lost, the finished ones are in results/.")
    print(f"All done in {clock(time.time() - start)}." + (f" FAILED: {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
