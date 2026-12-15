"""Command-line interface.

    lstar tasks     CONFIG                 list tasks with their array index
    lstar systems   CONFIG                 build integrals, FCI, orbital entropies, orderings (molecules)
    lstar run       CONFIG (--task-id I [I ...] | --all | --chunk K/M) [--workers W] [--skip-done]
    lstar analyze   CONFIG                 tables (CSV/JSON) and hypothesis tests
    lstar figures   CONFIG                 figures (PDF)
    lstar export-hw CONFIG --task KEY --layers 2 3 4 --out FILE.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _limit_threads(n: int) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(n))


def _run_one(cfg_path: str, idx: int, skip_done: bool) -> str:
    from .config import Study
    from .pipeline import MolTask, run_molecule, run_spin

    st = Study.load(cfg_path)
    task = st.tasks()[idx]
    done = st.out / "runs" / f"{task.key}.json"
    if skip_done and done.exists():
        return f"[{idx}] {task.key}: exists, skipped"
    t0 = time.time()
    if isinstance(task, MolTask):
        run_molecule(task, st.out, dense_max=st.dense_max, chebyshev=st.chebyshev, chebyshev_max_terms=st.chebyshev_max_terms)
    else:
        run_spin(task, st.out, pite=bool(st.raw["heisenberg"].get("pite", True)))
    return f"[{idx}] {task.key}: {time.time() - t0:.1f} s"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lstar", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("tasks", "systems", "analyze", "figures"):
        s = sub.add_parser(name)
        s.add_argument("config")
    r = sub.add_parser("run")
    r.add_argument("config")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--task-id", type=int, nargs="+")
    g.add_argument("--all", action="store_true")
    g.add_argument("--chunk", help="K/M: tasks with index %% M == K (for Slurm job arrays)")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--threads", type=int, default=1, help="BLAS threads per worker")
    r.add_argument("--skip-done", action="store_true")
    e = sub.add_parser("export-hw")
    e.add_argument("config")
    e.add_argument("--task", required=True)
    e.add_argument("--layers", type=int, nargs="+", default=None, help="default: round(L*)-1, round(L*), round(L*)+1")
    e.add_argument("--out", required=True)
    a = p.parse_args(argv)

    if a.cmd == "run":
        _limit_threads(a.threads)
    from .config import Study

    st = Study.load(a.config)
    if a.cmd == "tasks":
        for i, t in enumerate(st.tasks()):
            print(f"{i:4d}  {t.key}  layers={t.n_layers}")
        return 0
    if a.cmd == "systems":
        from .pipeline import prepare_systems

        keys = prepare_systems(st.series(), st.out, seed=int(st.raw.get("seed", 0)))
        print(f"{len(keys)} systems in {st.out / 'systems'}")
        return 0
    if a.cmd == "run":
        n_tasks = len(st.tasks())
        if a.chunk:
            k, m = (int(x) for x in a.chunk.split("/"))
            ids = [i for i in range(n_tasks) if i % m == k]
        else:
            ids = list(range(n_tasks)) if a.all else a.task_id
        # a failing task is reported and the others continue; the exit code is 1 if any task failed
        failed = []
        if a.workers <= 1:
            for i in ids:
                try:
                    print(_run_one(a.config, i, a.skip_done), flush=True)
                except Exception as exc:  # noqa: BLE001
                    failed.append(i)
                    print(f"[{i}] FAILED: {type(exc).__name__}: {exc}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = {ex.submit(_run_one, a.config, i, a.skip_done): i for i in ids}
                for f in as_completed(futs):
                    try:
                        print(f.result(), flush=True)
                    except Exception as exc:  # noqa: BLE001
                        failed.append(futs[f])
                        print(f"[{futs[f]}] FAILED: {type(exc).__name__}: {exc}", flush=True)
        if failed:
            print(f"{len(failed)} task(s) failed: {sorted(failed)}", flush=True)
            return 1
        return 0
    if a.cmd == "analyze":
        from .analysis import analyze

        res = analyze(st)
        print(json.dumps(res.get("hypotheses", {}), indent=1))
        return 0
    if a.cmd == "figures":
        from .figures import make_figures

        for f in make_figures(st):
            print(f)
        return 0
    if a.cmd == "export-hw":
        from .hardware import export_layers

        info = export_layers(st, a.task, a.layers, Path(a.out))
        print(json.dumps(info, indent=1))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
