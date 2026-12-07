"""Run run_mesh.py on many inputs with a process pool; one log per segment, one result line per segment.

Usage: run_all.py <workers> <input.npz>...   (or a single text file that lists the inputs)
"""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[var] = "1"

import contextlib
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

OUT = Path(os.environ.get("RETARGET_CMP", ".")) / "outputs" / "mesh"


def job(src: str) -> dict:
    src = Path(src)
    dst = OUT / src.parent.name / src.name
    if dst.exists():
        return {"segment": src.stem, "source": src.parent.name, "skipped": True}
    import run_mesh

    log = OUT / "_logs" / src.parent.name / f"{src.stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            return run_mesh.run(src, dst)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return {"segment": src.stem, "source": src.parent.name, "error": traceback.format_exc().strip().splitlines()[-1]}


def main() -> None:
    workers, rest = int(sys.argv[1]), sys.argv[2:]
    inputs = Path(rest[0]).read_text().split() if len(rest) == 1 and rest[0].endswith(".txt") else rest
    inputs.sort(key=lambda p: -os.path.getsize(p))  # long clips first
    results = OUT / "_logs" / "results.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(workers, maxtasksperchild=50) as pool, open(results, "a") as f:
        for n, r in enumerate(pool.imap_unordered(job, inputs, chunksize=1), 1):
            r["done"] = n
            r["wall"] = round(time.time() - t0, 1)
            f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
