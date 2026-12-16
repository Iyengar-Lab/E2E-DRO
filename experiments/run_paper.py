"""Run the paper's experiments and write their reports.

Usage:
    uv run python experiments/run_paper.py 1 --n-jobs 8
    uv run python experiments/run_paper.py 1 2 3 4 5 --n-jobs 8
    uv run python experiments/run_paper.py 1 --smoke --n-jobs 4      # quick end-to-end check
    uv run python experiments/run_paper.py 1 --resume 2026-12-15_093000 --n-jobs 8

Every invocation is a run, saved in a folder named by its start time (local), shared by the
experiments of the invocation:

    results/experiments/<experiment>/<YYYY-MM-DD_HHMMSS>/
        <system>/      results per system (see e2edro.runner)
        report/        the paper's tables and figures, timing tables (see e2edro.report)
        run.log        log
        run.json       start and end times, status, command, git commit, machine

--resume <run> continues that run instead of starting a new one: systems already saved there are
loaded (so an interrupted run picks up where it stopped, and a finished one only rebuilds its
report); --rerun recomputes systems within it. --smoke uses a tiny cross-validation grid (one
learning rate, 1-2 epochs) and saves under <experiment>_smoke, to check the pipeline in minutes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

from e2edro.paper import experiment
from e2edro.report import timing, write_report
from e2edro.runner import ExperimentSpec, environment, new_run_id, run_dir, run_experiment

REPO = Path(__file__).resolve().parents[1]

# A library imported by the workers calls torch.jit.script on Windows, which torch now flags as
# deprecated (one FutureWarning per process). Harmless; silenced here and, via PYTHONWARNINGS, in
# the worker processes (which inherit the environment).
_JIT_WARNING = "`torch.jit.script` is deprecated"
warnings.filterwarnings("ignore", message=_JIT_WARNING, category=FutureWarning)
os.environ["PYTHONWARNINGS"] = ",".join(
    filter(None, [os.environ.get("PYTHONWARNINGS"), f"ignore:{_JIT_WARNING}:FutureWarning"])
)


def _smoke(spec: ExperimentSpec) -> ExperimentSpec:
    cv = dataclasses.replace(spec.cv, learning_rates=(0.0125,), epochs=(1, 2))
    return dataclasses.replace(spec, name=f"{spec.name}_smoke", cv=cv)


def _git() -> dict[str, str | bool]:
    """Current commit and whether the working tree has uncommitted changes (best effort)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return {"commit": commit, "uncommitted_changes": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "uncommitted_changes": True}


def _record(folder: Path, invocation: dict) -> None:
    """Append this invocation to run.json (a resumed run has several)."""
    path = folder / "run.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"invocations": []}
    record["run"] = folder.name
    record["invocations"].append(invocation)
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def _log_to(path: Path) -> logging.Handler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    return handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="+", type=int, help="Experiment numbers (1-5).")
    parser.add_argument("--systems", nargs="*", help="Run only these systems.")
    parser.add_argument("--rerun", nargs="*", help="Recompute these systems (no names: all).")
    parser.add_argument("--n-jobs", type=int, default=1, help="Worker processes.")
    parser.add_argument("--root", type=Path, default=None, help="Results root folder.")
    parser.add_argument("--resume", default=None, help="Continue this run (its folder name).")
    parser.add_argument("--smoke", action="store_true", help="Tiny CV grid (pipeline check).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    run = args.resume if args.resume else new_run_id()
    rerun = False if args.rerun is None else (True if not args.rerun else args.rerun)
    for number in args.experiments:
        spec = experiment(number)
        spec = _smoke(spec) if args.smoke else spec
        folder = run_dir(spec, run, args.root)
        if args.resume and not folder.is_dir():
            sys.exit(f"No run {run!r} for {spec.name} (expected {folder}).")
        invocation: dict = {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "n_jobs": args.n_jobs,
            "git": _git(),
            "environment": environment(),
            "status": "running",
        }
        folder.mkdir(parents=True, exist_ok=True)
        handler = _log_to(folder / "run.log")
        logging.getLogger(__name__).info("Run folder: %s", folder)
        start = time.perf_counter()
        try:
            result = run_experiment(
                spec,
                systems=args.systems,
                n_jobs=args.n_jobs,
                root=args.root,
                rerun=rerun,
                run=run,
            )
            write_report(result, folder / "report")
            invocation["status"] = "completed"
        except BaseException as exc:  # record interrupted and failed runs too, then re-raise
            invocation["status"] = f"failed: {type(exc).__name__}: {exc}"
            raise
        finally:
            invocation["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            invocation["wall_s"] = round(time.perf_counter() - start, 1)
            _record(folder, invocation)
            logging.getLogger().removeHandler(handler)
            handler.close()
        with pd.option_context("display.width", 160, "display.max_columns", 20):
            print(f"\n=== {spec.name} ===\n{result.summary.round(3).to_string()}")
            columns = [
                "wall",
                "cv_wall",
                "rolling_wall",
                "worker",
                "fallback_rate",
                "inaccurate_rate",
            ]
            print(f"\nRuntime (s) per system:\n{timing(result)[columns].astype(float).round(3)}")
        print(f"\nTotal {invocation['wall_s']}s. Results: {folder}")


if __name__ == "__main__":
    main()
