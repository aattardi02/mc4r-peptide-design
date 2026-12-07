#!/usr/bin/env python
"""Run designs for one peptide class. Writes straight to that class's CSV.

    python run_shard.py --len 16 --n 150 --seed-start 200        # cyclic 16-mer
    python run_shard.py --len 12 --n 150 --seed-start 0 --linear # linear 12-mer

Safe to interrupt (Ctrl-C or pkill): every finished design is already on disk,
and re-running the same command resumes where it stopped.
"""
import os, sys, argparse

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.18")

ap = argparse.ArgumentParser()
ap.add_argument("--len", type=int, required=True, dest="blen")
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--seed-start", type=int, default=0)
ap.add_argument("--linear", action="store_true")
ap.add_argument("--shard", type=int, default=None,
                help="only for parallel runs; writes designs_shard<N>.csv")
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.dirname(HERE))      # repository root: AlphaFold weights are read from ./params

import jax.numpy as jnp
if not hasattr(jnp, "_unpatched_clip"):
    jnp._unpatched_clip = jnp.clip
    def _pc(x, a_min=None, a_max=None, *ar, **kw):
        mn = kw.pop("a_min", a_min); mx = kw.pop("a_max", a_max)
        return (jnp._unpatched_clip(x, mn, mx, *ar, **kw)
                if (mn is not None or mx is not None)
                else jnp._unpatched_clip(x, *ar, **kw))
    jnp.clip = _pc

import mc4r_helpers as H

cyclic = not a.linear
seed_start = a.seed_start + (a.shard * a.n if a.shard is not None else 0)
out = f"designs_shard{a.shard}.csv" if a.shard is not None else None  # None = class CSV

print(f"{H.class_tag(a.blen, cyclic)}: {a.n} designs, seeds "
      f"{seed_start}-{seed_start + a.n - 1}")
print(f"writing {out or H.class_csv(a.blen, cyclic)}\n", flush=True)

free = H.gpu_status()
if free < 6000:
    sys.exit(f"only {free} MiB free - not starting, someone else needs the card")

m = H.make_model(binder_len=a.blen, cyclic=cyclic)
H.run_batch(m, n_designs=a.n, seed_start=seed_start, cyclic=cyclic, csv_path=out)
print("\ndone")
