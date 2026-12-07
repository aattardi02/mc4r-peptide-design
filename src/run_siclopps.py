#!/usr/bin/env python
"""One job of cyclic 4-7-mer designs (AfCycDesign) with the SICLOPPS rules.

This is the logic of design_siclopps_tetra_penta.ipynb as a stand-alone script
(no mc4r_helpers, no other module of ours). Rules, identical to the notebook:

  * head-to-tail cyclic peptide of --len residues (4, 5, 6 or 7)
  * residue 1 is Cys, Ser or Thr only (--first-aa, default CST)
  * residues 2..L: all 20 amino acids, INCLUDING Cys and Met (nothing is excluded)
  * 3 of the 7 pocket hotspots [97,129,197,258,261,284,288], drawn at random ONCE per
    process (= once per job) unless --hotspots / --hotspot-seed is given; written to
    every CSV row
  * pssm_semigreedy 120 soft + 32 hard steps, 5 models, 0 recycles, score pLDDT x ipTM

    python run_siclopps.py --len 4 --n 150 --seed-start 1000 --task-id 0

Writes   <outdir>/cyc<L>_task<id>.csv   (12 columns, one file per job, never shared;
         scores are the AVERAGE over the two AlphaFold models that ColabDesign's binder
         protocol uses, model_1_ptm and model_2_ptm)
         <pdb-root>/cyc<L>/cyc<L>_seed<seed>.pdb        structure from AlphaFold model 1
         <pdb-root>/cyc<L>_m2/cyc<L>_seed<seed>.pdb     the SAME design, structure from model 2
         <outdir>/permodel/cyc<L>_task<id>.csv          pLDDT / ipTM / pTM of each model separately
Rule for finding the second structure: same file name in the sibling folder "<folder>_m2".
Re-running the same command skips seeds already in the CSV, so a restarted job resumes.
"""
import os, sys, csv, time, argparse
from datetime import datetime

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")      # cluster: the node is ours

ap = argparse.ArgumentParser()
ap.add_argument("--len", type=int, required=True, dest="blen")
ap.add_argument("--n", type=int, required=True, help="designs in this job")
ap.add_argument("--seed-start", type=int, required=True)
ap.add_argument("--task-id", type=int, default=0)
ap.add_argument("--outdir", default="chunks")
ap.add_argument("--pdb-root", default="pdbs")
ap.add_argument("--first-aa", default="CST")
ap.add_argument("--hotspots", default=None, help='pin the subset, e.g. "97,197,261"')
ap.add_argument("--hotspot-seed", type=int, default=None, help="repeat an earlier random draw")
ap.add_argument("--target", default="structures/6w25_claude_cropped_140.pdb")
ap.add_argument("--soft", type=int, default=120)
ap.add_argument("--hard", type=int, default=32)
ap.add_argument("--models", type=int, default=5)
ap.add_argument("--recycles", type=int, default=0)
ap.add_argument("--lr", type=float, default=0.1)
a = ap.parse_args()

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root (weights are read from ./params)
os.chdir(HERE)

POOL, N_HOTSPOTS = [97, 129, 197, 258, 261, 284, 288], 3
FIELDS = ["timestamp", "seed", "binder_len", "cyclic", "hotspots", "seq",
          "plddt", "ptm", "i_ptm", "composite", "loss", "seconds"]
L = a.blen
assert L in (4, 5, 6, 7), "cyclic rings of 4-7 residues only"
assert a.first_aa and set(a.first_aa) <= set("CST"), "residue 1 must be Cys, Ser and/or Thr"
assert os.path.isfile(a.target), f"target not found: {os.path.abspath(a.target)}"

import numpy as np

# ---- JAX compatibility: ColabDesign v1.1.1 calls jnp.clip(a_min=, a_max=) ------------
import jax.numpy as jnp
if not hasattr(jnp, "_unpatched_clip"):
    jnp._unpatched_clip = jnp.clip
    def _patched_clip(x, a_min=None, a_max=None, *args, **kwargs):
        lo, hi = kwargs.pop("a_min", a_min), kwargs.pop("a_max", a_max)
        if lo is not None or hi is not None:
            return jnp._unpatched_clip(x, lo, hi, *args, **kwargs)
        return jnp._unpatched_clip(x, *args, **kwargs)
    jnp.clip = _patched_clip

from colabdesign import mk_afdesign_model
from colabdesign.af.alphafold.common import residue_constants

# ---- hotspots: once per process -----------------------------------------------------
if a.hotspots:
    chosen = sorted(int(h) for h in a.hotspots.split(","))
    assert len(chosen) == N_HOTSPOTS and set(chosen) <= set(POOL), f"hotspots must be 3 of {POOL}"
else:
    rng = np.random.default_rng(a.hotspot_seed)
    chosen = sorted(int(h) for h in rng.choice(POOL, size=N_HOTSPOTS, replace=False))
HOTSPOTS = ",".join(map(str, chosen))

# ---- model: binder hallucination, NO rm_aa (nothing is excluded) ---------------------
af_model = mk_afdesign_model(protocol="binder", use_multimer=False,
                             num_recycles=a.recycles, recycle_mode="sample")
af_model.prep_inputs(pdb_filename=a.target, chain="A", binder_len=L,
                     hotspot=HOTSPOTS, rm_target_seq=False, ignore_missing=False)

# ---- head-to-tail cyclic offset (AfCycDesign, Rettie et al. 2025, offset_type=2) -----
res_idx = af_model._inputs["residue_index"]
offset  = np.array(res_idx[:, None] - res_idx[None, :])
i       = np.arange(L)
ring    = i[:, None] - i[None, :]
around  = np.abs(np.stack([i, i + L], -1)[:, None, :, None]
                 - np.stack([i, i + L], -1)[None, :, None, :]).min((2, 3))
around[around < np.abs(ring)] *= -1
offset[af_model._target_len:, af_model._target_len:] = around * np.sign(ring)
af_model._inputs["offset"] = offset

# ---- residue-1 rule: row 0 only C/S/T; rows 1..L-1 untouched (Cys and Met are free) --
bias = np.zeros((L, 20))
bias[0, :] = -1e6
for aa in a.first_aa:
    bias[0, residue_constants.restype_order[aa]] = 0.0

# ---- run -------------------------------------------------------------------------------
os.makedirs(a.outdir, exist_ok=True)
pdb_dir  = os.path.join(a.pdb_root, f"cyc{L}")
os.makedirs(pdb_dir, exist_ok=True)
csv_path = os.path.join(a.outdir, f"cyc{L}_task{a.task_id:04d}.csv")

done = set()
if os.path.isfile(csv_path):
    with open(csv_path) as f:
        done = {int(r["seed"]) for r in csv.DictReader(f)}
is_new = not os.path.isfile(csv_path)
out    = open(csv_path, "a", newline="")
writer = csv.DictWriter(out, fieldnames=FIELDS)
if is_new:
    writer.writeheader(); out.flush()

MODEL_FIELDS = ["seed", "plddt_m1", "iptm_m1", "ptm_m1", "plddt_m2", "iptm_m2", "ptm_m2"]
pm_dir = os.path.join(a.outdir, "permodel")             # a subfolder: never matched by chunks/cyc*_task*.csv
os.makedirs(pm_dir, exist_ok=True)
pm_path = os.path.join(pm_dir, f"cyc{L}_task{a.task_id:04d}.csv")
pm_new  = not os.path.isfile(pm_path)
pm_out  = open(pm_path, "a", newline="")
pm_writer = csv.DictWriter(pm_out, fieldnames=MODEL_FIELDS)
if pm_new:
    pm_writer.writeheader(); pm_out.flush()

print(f"task {a.task_id}: cyc{L} | {a.n} designs, seeds {a.seed_start}-{a.seed_start + a.n - 1} "
      f"| target {af_model._target_len} aa | hotspots {HOTSPOTS} | residue 1 in {{{','.join(a.first_aa)}}} "
      f"| {len(done)} already done -> {csv_path}", flush=True)

models = af_model._model_names[:a.models]
t_start, n_run = time.time(), 0
for k in range(a.n):
    seed = a.seed_start + k
    if seed in done:
        continue
    t0 = time.time()
    af_model.restart(seed=seed, bias=bias)          # restart() rebuilds the bias: pass it every time
    af_model.set_optimizer(optimizer="sgd", learning_rate=a.lr, norm_seq_grad=True)
    af_model.design_pssm_semigreedy(a.soft, a.hard, num_recycles=a.recycles, models=models, dropout=True)
    dt = time.time() - t0

    log   = af_model._tmp["best"]["aux"]["log"]
    seq   = af_model.get_seqs()[0]
    plddt = float(log["plddt"])
    iptm  = float(log.get("i_ptm", np.nan))
    # fail fast: a broken rule must stop the job, not burn node-hours
    assert len(seq) == L and seq[0] in a.first_aa, f"rule broken: {seq}"
    writer.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"),
                     "seed": seed, "binder_len": L, "cyclic": True, "hotspots": HOTSPOTS,
                     "seq": seq, "plddt": round(plddt, 4),
                     "ptm": round(float(log.get("ptm", np.nan)), 4), "i_ptm": round(iptm, 4),
                     "composite": round(plddt * iptm, 4),
                     "loss": round(float(log.get("loss", np.nan)), 4), "seconds": round(dt, 1)})
    out.flush()

    # ---- both models: scores of each, and one structure file each ---------------------
    # log[] above is the AVERAGE of the two models; aux["all"] holds them separately.
    aux = af_model._tmp["best"]["aux"]["all"]
    pl  = np.asarray(aux["plddt"])[:, af_model._target_len:].mean(-1)       # binder pLDDT per model
    ip, pt = np.asarray(aux["i_ptm"]), np.asarray(aux["ptm"])
    assert len(pl) == 2, f"expected 2 AlphaFold models, got {len(pl)}"
    pm_writer.writerow({"seed": seed, **{f"{k}_m{n + 1}": round(float(v[n]), 4)
                                         for k, v in (("plddt", pl), ("iptm", ip), ("ptm", pt)) for n in range(2)}})
    pm_out.flush()

    blocks, cur = [], None                          # save_pdb() writes one MODEL block per model
    for line in af_model.save_pdb().splitlines():
        if line.startswith("MODEL"):
            cur = []
        elif line.startswith("ENDMDL"):
            blocks.append(cur); cur = None
        elif cur is not None and line.startswith(("ATOM", "HETATM", "TER")):
            cur.append(line)
    assert len(blocks) == 2, f"expected 2 MODEL blocks, got {len(blocks)}"
    for n, atoms in enumerate(blocks, start=1):
        folder = pdb_dir if n == 1 else pdb_dir + "_m2"
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"cyc{L}_seed{seed:05d}.pdb"), "w") as f:
            f.write("\n".join(atoms) + "\nEND\n")

    n_run += 1
    eta = (time.time() - t_start) / n_run * (a.n - len(done) - n_run) / 3600
    print(f"[{len(done) + n_run}/{a.n}] cyc{L} seed={seed} {seq} pLDDT={plddt:.3f} ipTM={iptm:.3f} "
          f"comp={plddt * iptm:.3f} {dt / 60:.1f}min | ETA {eta:.1f}h", flush=True)

out.close(); pm_out.close()
print("task complete", flush=True)
