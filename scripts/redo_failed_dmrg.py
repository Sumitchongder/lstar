"""Move DMRG-reference runs whose DMRG warm-up converged to the wrong state (reference fidelity with the exact
ground state below --min-fid) out of results/<study>/runs, so that `lstar run ... --skip-done` recomputes them
with the fixed warm-up (src/lstar/dmrg.py, 15 Dec 2026). The moved files are kept in runs_failed_dmrg/.

    python scripts/redo_failed_dmrg.py configs/posthoc.yaml [--min-fid 0.05] [--dry-run]
    python scripts/redo_failed_dmrg.py configs/posthoc.yaml --all --dest runs_dmrg_v031   # v0.3.2: archive every
                                                                                           # DMRG-reference run
"""

from __future__ import annotations

import argparse
import json
import shutil

from lstar.config import Study


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--min-fid", type=float, default=0.05)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all", action="store_true", help="move every DMRG-reference run, whatever its fidelity")
    ap.add_argument("--dest", default="runs_failed_dmrg")
    a = ap.parse_args()
    st = Study.load(a.config)
    runs = st.out / "runs"
    dest = st.out / a.dest
    moved = []
    for p in sorted(runs.glob("*_dmrgM*.json")):
        r = json.loads(p.read_text())
        if a.all or r.get("ref_fid", 1.0) < a.min_fid:
            moved.append((p.stem, r["ref_fid"], r.get("ref_energy_error")))
            if not a.dry_run:
                dest.mkdir(parents=True, exist_ok=True)
                for ext in (".json", ".npz"):
                    src = runs / f"{p.stem}{ext}"
                    if src.exists():
                        shutil.move(str(src), str(dest / src.name))
    for k, f, e in moved:
        print(f"{'would move' if a.dry_run else 'moved'} {k}: ref_fid={f:.2e}, ref_energy_error={e}")
    print(f"{len(moved)} runs")


if __name__ == "__main__":
    main()
