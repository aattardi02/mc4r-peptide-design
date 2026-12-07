"""
Helpers for the Møller et al. MC4R binder-hallucination workflow.

WHY THIS FILE EXISTS
--------------------
Editing the notebook forces a revert, which restarts the kernel and throws
away af_model. Editing THIS file does not. After Claude changes it, run:

    import importlib, mc4r_helpers as H; importlib.reload(H)

and the new code is live. Your af_model, your designs, your kernel: untouched.
"""
import os, csv, time, subprocess
from datetime import datetime

import numpy as np

__version__ = "2.7"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # repository root

# Target receptor: 6W25 cut by a plane across the helix bundle (136 residues,
# all 20 pocket residues present). Numbering is original 6W25.
TARGET_PDB = os.path.join(ROOT, "structures", "6w25_claude_cropped_140.pdb")
# The crop the 5,241-design campaign used (132 residues).
LEGACY_TARGET_PDB = os.path.join(ROOT, "structures", "6w25_cropped_manual.pdb")

DEFAULT_BINDER_LEN = 4

# The seven pocket hotspots available (paper Methods). Each run draws
# N_HOTSPOTS of them at random; the pool itself never changes.
HOTSPOT_POOL = [97, 129, 197, 258, 261, 284, 288]
N_HOTSPOTS   = 3
LEGACY_HOTSPOTS = "97,197,261"


def random_hotspots(k=N_HOTSPOTS, seed=None, pool=HOTSPOT_POOL):
    """Draw k of the pool residues, e.g. '129,258,288' (sorted, comma string).
    seed=None -> fresh entropy every call; pass an int to reproduce a draw."""
    rng = np.random.default_rng(seed)
    return ",".join(str(int(h)) for h in sorted(rng.choice(pool, size=k, replace=False)))

MASTER_CSV = "designs_all.csv"   # legacy; kept so old calls still resolve


def class_tag(binder_len, cyclic):
    return f"{'cyc' if cyclic else 'lin'}{binder_len}"


def class_csv(binder_len, cyclic, prefix="designs"):
    """One file per (length, geometry): designs_cyc16.csv, designs_lin8.csv, ..."""
    return f"{prefix}_{class_tag(binder_len, cyclic)}.csv"


def list_class_csvs(prefix="designs"):
    """All per-class files, ignoring shard scratch files and the legacy master."""
    import glob
    out = []
    for f in sorted(glob.glob(f"{prefix}_*.csv")):
        base = os.path.basename(f)
        if "shard" in base or base == "designs_all.csv":
            continue
        out.append(f)
    return out


def load_all(prefix="designs"):
    """Every design across every per-class file."""
    rows = []
    for f in list_class_csvs(prefix):
        rows += list(csv.DictReader(open(f)))
    return rows
PDB_DIR    = "pdbs"
FIELDS = ["timestamp", "seed", "binder_len", "cyclic", "hotspots", "seq",
          "plddt", "ptm", "i_ptm", "composite", "loss", "seconds"]


# ---------------------------------------------------------------- compat ----
def fix_matplotlib():
    """Patch colabdesign's plotting for a modern matplotlib + no system ffmpeg.

    1. matplotlib >=3.9 removed cm.get_cmap, which plot.py:118 calls.
    2. animate() calls to_html5_video(), needing an ffmpeg BINARY. apt-get
       needs root here, so we use the one imageio-ffmpeg ships as a wheel.
       If that is missing, fall back to to_jshtml() (no dependency, but it
       base64s every frame and blows past matplotlib's 20 MB embed limit).

    Plotting only. Never touches design results.
    """
    import matplotlib, matplotlib.cm
    from matplotlib import animation as _anim
    msgs = []

    if not hasattr(matplotlib.cm, "get_cmap"):
        matplotlib.cm.get_cmap = lambda name=None, lut=None: matplotlib.colormaps[
            name if isinstance(name, str) else matplotlib.rcParams["image.cmap"]]
        msgs.append("cm.get_cmap shimmed")

    # undo any earlier jshtml monkeypatch so we can re-decide cleanly
    if hasattr(_anim.Animation, "_orig_to_html5_video"):
        _anim.Animation.to_html5_video = _anim.Animation._orig_to_html5_video
        del _anim.Animation._orig_to_html5_video

    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        matplotlib.rcParams["animation.writer"] = "ffmpeg"
        msgs.append("ffmpeg via imageio-ffmpeg (real mp4, ~1-2 MB)")
    except Exception:
        if not _anim.writers.is_available(matplotlib.rcParams["animation.writer"]):
            _anim.Animation._orig_to_html5_video = _anim.Animation.to_html5_video
            _anim.Animation.to_html5_video = (
                lambda self, embed_limit=None: _anim.Animation.to_jshtml(self))
            msgs.append("no ffmpeg -> to_jshtml() (large; use dpi=60)")

    return "; ".join(msgs) if msgs else "nothing to patch"


# ------------------------------------------------------------------- gpu ----
def gpu_status(verbose=True):
    """Report GPU usage and any other users' processes. Returns free MiB."""
    tot, used, free, util = [int(x) for x in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"]).decode().strip().split(", ")]
    # RTX 3090 Ti is a consumer card - sustained heat is the wear concern
    try:
        temp, pwr, plim, fan = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,power.limit,fan.speed",
             "--format=csv,noheader,nounits"]).decode().strip().split(", ")
        temp, pwr, plim = int(temp), float(pwr), float(plim)
        if verbose:
            state = ("idle" if temp < 50 else "warm, fine" if temp < 75
                     else "hot - watch it" if temp < 83 else "THROTTLING RANGE")
            print(f"card: {temp} C ({state}) | {pwr:.0f}/{plim:.0f} W | fan {fan}%")
    except Exception:
        pass
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
         "--format=csv,noheader"]).decode().strip()
    if verbose:
        print(f"GPU: {used}/{tot} MiB used | {free} MiB free | {util}% util")
        if apps:
            for line in apps.splitlines():
                pid = line.split(",")[0].strip()
                who = subprocess.run(["ps", "-o", "user=,etime=,cmd=", "-p", pid],
                                     capture_output=True, text=True).stdout.strip()
                print(f"  pid {pid}: {who[:100]}")
        else:
            print("  (no compute processes)")
    return free


# ----------------------------------------------------------------- batch ----
def single_model_pdb(pdb_str, model=1):
    """ColabDesign's save_pdb writes one MODEL block per AlphaFold model that
    scored the design. In the binder protocol (templates forced on) that is
    always models 1 and 2, so every file has MODEL 1 + MODEL 2 - two separate
    predictions, up to ~3-4 A apart. Keep only one and drop the MODEL/ENDMDL
    wrappers, so a reader that does not understand MODEL cannot merge them
    into one overlaid structure. The CSV scores are unaffected (they are the
    average over both models)."""
    blocks, cur, in_model = [], [], False
    for line in pdb_str.splitlines():
        if line.startswith("MODEL"):
            cur, in_model = [], True
        elif line.startswith("ENDMDL"):
            blocks.append(cur); in_model = False
        elif in_model and line.startswith(("ATOM", "HETATM", "TER")):
            cur.append(line)
    if not blocks:                      # no MODEL records: already single
        return pdb_str
    return "\n".join(blocks[model - 1]) + "\nEND\n"


def run_batch(af_model, n_designs=1, seed_start=0, cyclic=True,
              rm_aa="C,M", hotspots=None,
              num_models=5, num_recycles=0,
              soft_iters=120, hard_iters=32,
              save_pdbs=True, csv_path=None, pdb_dir=PDB_DIR,
              pdb_models=1):
    """Run n_designs designs, appending one row per design to csv_path.

    Resumable: skips (cyclic, binder_len, seed) combinations already present.
    Crash-safe: each row is flushed to disk immediately.
    Reuses af_model, so JAX compiles once per (binder_len, cyclic).

    pdb_models=1 writes a single-model PDB (AlphaFold model 1); "all" keeps
    ColabDesign's native file with one MODEL block per AlphaFold model (2).
    """
    binder_len = af_model._binder_len
    tag = class_tag(binder_len, cyclic)
    if hotspots is None:       # what make_model drew for this model
        hotspots = getattr(af_model, "_hotspots", LEGACY_HOTSPOTS)
    if csv_path is None:
        csv_path = class_csv(binder_len, cyclic)   # e.g. designs_cyc16.csv
    if save_pdbs:
        os.makedirs(pdb_dir, exist_ok=True)

    done = set()
    if os.path.isfile(csv_path):
        with open(csv_path) as fh:
            done = {(r["cyclic"], int(r["binder_len"]), int(r["seed"]))
                    for r in csv.DictReader(fh)}
        print(f"{csv_path}: {len(done)} design(s) already recorded")

    is_new = not os.path.isfile(csv_path)
    fh = open(csv_path, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if is_new:
        writer.writeheader(); fh.flush()

    flags = {"num_recycles": num_recycles,
             "models": af_model._model_names[:num_models],
             "dropout": True}

    t_start, n_run, n_skip = time.time(), 0, 0
    try:
        for i in range(n_designs):
            seed_i = seed_start + i
            if (str(cyclic), binder_len, seed_i) in done:
                n_skip += 1
                continue

            t0 = time.time()
            # rm_aa must be repeated here: restart() -> set_seq() rebuilds the
            # bias, so a bare restart() would silently drop the C/M exclusion.
            af_model.restart(seed=seed_i, rm_aa=rm_aa)
            af_model.set_optimizer(optimizer="sgd", learning_rate=0.1,
                                   norm_seq_grad=True)
            af_model.design_pssm_semigreedy(soft_iters, hard_iters, **flags)
            dt = time.time() - t0

            log   = af_model._tmp["best"]["aux"]["log"]
            seq   = af_model.get_seqs()[0]
            plddt = float(log["plddt"])
            iptm  = float(log.get("i_ptm", np.nan))

            writer.writerow({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "seed": seed_i, "binder_len": binder_len, "cyclic": cyclic,
                "hotspots": hotspots, "seq": seq,
                "plddt": round(plddt, 4),
                "ptm": round(float(log.get("ptm", np.nan)), 4),
                "i_ptm": round(iptm, 4),
                "composite": round(plddt * iptm, 4),
                "loss": round(float(log.get("loss", np.nan)), 4),
                "seconds": round(dt, 1)})
            fh.flush()
            if save_pdbs:
                pdb_path = f"{pdb_dir}/{tag}_seed{seed_i:05d}.pdb"
                if pdb_models == "all":
                    af_model.save_pdb(pdb_path)
                else:
                    with open(pdb_path, "w") as pf:
                        pf.write(single_model_pdb(af_model.save_pdb(), pdb_models))

            n_run += 1
            rate = (time.time() - t_start) / n_run
            eta  = (n_designs - i - 1) * rate
            print(f"[{i+1}/{n_designs}] {tag} seed={seed_i} {seq} "
                  f"pLDDT={plddt:.3f} ipTM={iptm:.3f} comp={plddt*iptm:.3f} "
                  f"{dt/60:.1f}min | ETA {eta/3600:.1f}h", flush=True)
    except KeyboardInterrupt:
        # Ctrl-C is safe: every completed design is already on disk.
        print(f"\ninterrupted - {n_run} design(s) saved to {csv_path}")
    finally:
        fh.close()

    print(f"\n{n_run} new, {n_skip} skipped")
    return summarise(csv_path, top=0)


# -------------------------------------------------------------- analysis ----
def summarise(csv_path=None, top=10):
    """Summarise across every per-class file (or one file if csv_path given)."""
    if csv_path:
        rows = list(csv.DictReader(open(csv_path))) if os.path.isfile(csv_path) else []
        label = csv_path
    else:
        rows = load_all()
        label = ", ".join(os.path.basename(f) for f in list_class_csvs()) or "(none)"
    if not rows:
        print(f"no designs found in {label}")
        return []
    print(f"{label}: {len(rows)} design(s)")
    if rows:
        comp = [float(r["composite"]) for r in rows]
        pl   = [float(r["plddt"]) for r in rows]
        ip   = [float(r["i_ptm"]) for r in rows]
        print(f"  composite  mean {np.mean(comp):.3f}  max {np.max(comp):.3f}")
        print(f"  pLDDT      mean {np.mean(pl):.3f}  max {np.max(pl):.3f}")
        print(f"  ipTM       mean {np.mean(ip):.3f}  max {np.max(ip):.3f}")
    if top:
        print(f"\ntop {top} by composite (pLDDT x ipTM):")
        for r in sorted(rows, key=lambda r: -float(r["composite"]))[:top]:
            print(f"  {float(r['composite']):.3f}  {r['seq']:20s} "
                  f"pLDDT={r['plddt']} ipTM={r['i_ptm']} (seed {r['seed']})")
    return rows

# ------------------------------------------------------------- model prep ----
def add_cyclic_offset(model, offset_type=2):
    """Head-to-tail cyclic offset (AfCycDesign, Rettie et al. 2025).
    Call AFTER prep_inputs(); for protocol="binder" only the binder is cyclised."""
    def cyclic_offset(L):
        i = np.arange(L)
        ij = np.stack([i, i + L], -1)
        offset = i[:, None] - i[None, :]
        c_offset = np.abs(ij[:, None, :, None] - ij[None, :, None, :]).min((2, 3))
        if offset_type >= 2:
            a = c_offset < np.abs(offset)
            c_offset[a] = -c_offset[a]
        if offset_type == 3:
            idx = np.abs(c_offset) > 2
            c_offset[idx] = (32 * c_offset[idx]) / abs(c_offset[idx])
        return c_offset * np.sign(offset)

    idx = model._inputs["residue_index"]
    offset = np.array(idx[:, None] - idx[None, :])
    if model.protocol == "binder":
        offset[model._target_len:, model._target_len:] = cyclic_offset(model._binder_len)
    model._inputs["offset"] = offset


def safe_clear_mem():
    """colabdesign's clear_mem() uses jax.lib.xla_bridge.get_backend().live_buffers(),
    removed in JAX >=0.4.x/0.11. Try the modern path, then give up quietly -
    freeing buffers is an optimisation, not a correctness requirement."""
    try:
        from colabdesign import clear_mem as _cm
        _cm()
        return "colabdesign.clear_mem"
    except Exception:
        pass
    try:
        import jax, gc
        for buf in jax.live_arrays():
            buf.delete()
        gc.collect()
        return "jax.live_arrays"
    except Exception:
        import gc; gc.collect()
        return "gc only"


def make_model(binder_len=DEFAULT_BINDER_LEN, cyclic=True,
               target_pdb=TARGET_PDB, chain="A",
               hotspots=None, hotspot_seed=None, rm_aa="C,M",
               num_recycles=0, use_multimer=False, target_flexible=False):
    """Build + prep a model for one (binder_len, cyclic) combination.

    hotspots=None draws N_HOTSPOTS (3) of HOTSPOT_POOL at random, once per call,
    i.e. once per run. The draw is stored on the model (m._hotspots) and
    run_batch writes it into the 'hotspots' column of every CSV row. Pass a
    string like "97,197,261" to pin it, or hotspot_seed=<int> to repeat a draw.

    Changing length or geometry needs THIS, not a kernel restart. Costs one
    JAX recompile (~1-3 min). Everything else in your session survives.
    """
    from colabdesign import mk_afdesign_model
    if not os.path.isfile(target_pdb):
        raise FileNotFoundError(os.path.abspath(target_pdb))
    if hotspots is None:
        hotspots = random_hotspots(seed=hotspot_seed)
    chosen = [int(h) for h in str(hotspots).split(",") if h.strip()]
    if len(chosen) != N_HOTSPOTS or not set(chosen) <= set(HOTSPOT_POOL):
        raise ValueError(f"hotspots must be {N_HOTSPOTS} residues from "
                         f"{HOTSPOT_POOL}, got {hotspots!r}")
    safe_clear_mem()
    m = mk_afdesign_model(protocol="binder", use_multimer=use_multimer,
                          num_recycles=num_recycles, recycle_mode="sample")
    m.prep_inputs(pdb_filename=target_pdb, chain=chain, binder_len=binder_len,
                  hotspot=hotspots, rm_target_seq=target_flexible,
                  rm_aa=rm_aa, ignore_missing=False)
    if cyclic:
        add_cyclic_offset(m)
    m._hotspots = ",".join(map(str, chosen))
    print(f"prepped: target={m._target_len} binder={m._binder_len} cyclic={cyclic} "
          f"hotspots={m._hotspots}")
    return m


def run_sweep(specs, n_per=25, seed_start=0, **kw):
    """Run n_per designs for each (binder_len, cyclic) in specs.

    Groups by shape so JAX compiles ONCE per combination - never interleave
    lengths, or you pay a recompile on every single design.

        H.run_sweep([(13, True), (16, True), (12, False)], n_per=25)
    """
    for spec in specs:
        binder_len, cyclic = spec[0], spec[1]
        n = spec[2] if len(spec) > 2 else n_per
        print(f"\n{'='*60}\n{binder_len} aa, {'cyclic' if cyclic else 'linear'}"
              f" - {n} designs\n{'='*60}")
        m = make_model(binder_len=binder_len, cyclic=cyclic,
                       hotspots=kw.get("hotspots"),     # None = random draw
                       rm_aa=kw.get("rm_aa", "C,M"))
        run_batch(m, n_designs=n, seed_start=seed_start, cyclic=cyclic,
                  rm_aa=kw.get("rm_aa", "C,M"))
    return summarise(top=10)


def compare(csv_path=None):
    """Composite score per (length, geometry) - use this to decide where to invest."""
    rows = list(csv.DictReader(open(csv_path))) if csv_path else load_all()
    if not rows:
        print("no designs yet"); return
    groups = {}
    for r in rows:
        k = (int(r["binder_len"]), r["cyclic"] == "True")
        groups.setdefault(k, []).append(float(r["composite"]))
    print(f"{'len':>4} {'geom':>7} {'n':>4} {'mean':>7} {'max':>7} {'>=0.5':>6}")
    for (L, cyc), v in sorted(groups.items()):
        good = sum(1 for x in v if x >= 0.5)
        print(f"{L:>4} {'cyclic' if cyc else 'linear':>7} {len(v):>4} "
              f"{np.mean(v):>7.3f} {np.max(v):>7.3f} {good:>6}")


# ------------------------------------------------ paper's allocation ----
# Møller et al. allocation: ~1200 linear (8/10/11/12) + ~3800 cyclic (13/16)
PAPER_FULL  = [(8, False, 300), (10, False, 300), (11, False, 300),
               (12, False, 300), (13, True, 1900), (16, True, 1900)]
# Equal pilot across all six, to compare before committing
PILOT_ALL   = [(8, False, 50), (10, False, 50), (11, False, 50),
               (12, False, 50), (13, True, 50), (16, True, 50)]


# ------------------------------------------------------------- contact QC ----
# Canonical hMC4R orthosteric-pocket residues (Israeli 2021 Science 372:808;
# Zhang 2021 Cell Res 31:1163). Used to confirm designs bind the real pocket
# and not some face exposed by cropping the receptor.
POCKET_RES = [99, 100, 122, 126, 129, 133, 184, 185, 188, 193,
              257, 258, 261, 264, 268, 271, 284, 285, 288, 291]


def contacts(pdb_path, cutoff=4.0):
    """Target residues within `cutoff` A of the binder (chain B)."""
    tgt, bnd = {}, []
    for l in open(pdb_path):
        if not l.startswith("ATOM"):
            continue
        xyz = [float(l[30:38]), float(l[38:46]), float(l[46:54])]
        if l[21] == "A":
            tgt.setdefault(int(l[22:26]), []).append(xyz)
        elif l[21] == "B":
            bnd.append(xyz)
    if not bnd:
        return []
    B = np.array(bnd)
    hits = []
    for rid, atoms in tgt.items():
        d = np.linalg.norm(np.array(atoms)[:, None, :] - B[None, :, :], axis=-1)
        if d.min() < cutoff:
            hits.append(rid)
    return sorted(hits)


def _renumber_map(target_pdb=TARGET_PDB, design_pdb=None):
    """ColabDesign's save_pdb renumbers the target. Map design resnum -> 6W25
    resnum by pairing the two sorted residue lists positionally."""
    def nums(path, ch="A"):
        return sorted({int(l[22:26]) for l in open(path)
                       if l.startswith("ATOM") and l[21] == ch})
    src = nums(target_pdb)
    dst = nums(design_pdb)
    if len(src) != len(dst):
        raise ValueError(f"residue count mismatch: {len(src)} vs {len(dst)}")
    return dict(zip(dst, src))


def contact_check(pdb_dir=PDB_DIR, target_pdb=TARGET_PDB,
                  cutoff=4.0, verbose=True):
    """Fraction of each design's receptor contacts that fall in the orthosteric
    pocket, in ORIGINAL 6W25 numbering. Low values mean designs bind somewhere
    other than the pocket - e.g. a face exposed by over-cropping."""
    import glob
    pocket = set(POCKET_RES)
    rows, fracs = [], []
    for path in sorted(glob.glob(os.path.join(pdb_dir, "*.pdb"))):
        c = contacts(path, cutoff)
        if not c:
            continue
        m = _renumber_map(target_pdb, path)
        orig = [m[r] for r in c if r in m]
        if not orig:
            continue
        f = len(set(orig) & pocket) / len(orig)
        fracs.append(f)
        rows.append((os.path.basename(path), len(orig), f, orig))
    if not rows:
        print("no PDBs found"); return []
    fracs = np.array(fracs)
    print(f"{len(rows)} designs, contacts within {cutoff} A (6W25 numbering)")
    print(f"  pocket-contact fraction: mean {fracs.mean():.2f}  "
          f"min {fracs.min():.2f}  max {fracs.max():.2f}")
    print(f"  >=50% pocket contacts: {(fracs >= 0.5).sum()}/{len(fracs)}")
    print(f"  <20% pocket contacts : {(fracs < 0.2).sum()}/{len(fracs)}  <- bind elsewhere")
    if verbose:
        allc = {}
        for _, _, _, c in rows:
            for r in c:
                allc[r] = allc.get(r, 0) + 1
        print("\n  most-contacted 6W25 residues (n designs):")
        for r, n in sorted(allc.items(), key=lambda x: -x[1])[:14]:
            print(f"    {r:4d}  {n:3d}  {'POCKET' if r in pocket else ''}")
    return rows


# ------------------------------------------------------- Phase 0: controls ----
# Purified peptides with measured hMC4R EC50 (Møller et al., Table S1).
# Rows 1 and 4 are the controlled pair: SAME sequence, topology alone,
# >150-fold activity gap. This is the sharpest test of whether the composite
# score tracks activation at all.
CONTROLS = [
    ("APWREAYGLKTTNRWF", True,    340.0, "hit peptide"),
    ("APWRPAYGLKTTNRWF", True,      6.7, "E5P (best single substitution)"),
    ("APWREAPGLKTTNRWF", True,     39.0, "Y7P"),
    ("APWREAYGLKTTNRWF", False, 50000.0, "hit, LINEARISED (inactive)"),
]


def score_sequence(seq, model, num_models=5, num_recycles=0):
    """Score one fixed sequence through an already-prepped model.
    predict() saves/restores model state, so this does not disturb af_model."""
    model.predict(seq=seq,
                  models=model._model_names[:num_models],
                  num_models=num_models, sample_models=False,
                  num_recycles=num_recycles, verbose=False)
    log = model.aux["log"]
    plddt = float(log["plddt"])
    iptm  = float(log.get("i_ptm", np.nan))
    return {"seq": seq, "plddt": plddt, "ptm": float(log.get("ptm", np.nan)),
            "i_ptm": iptm, "composite": plddt * iptm}


def run_controls(controls=None, csv_path="controls.csv", num_models=5,
                 num_recycles=0, **kw):
    """Phase 0. Writes to controls.csv - NEVER touches designs_all.csv, because
    these are reference peptides, not designs, and would skew that distribution."""
    controls = controls or CONTROLS
    out = []
    # group by topology so we prep only two models (two JAX compiles, not four)
    for cyclic in (True, False):
        subset = [c for c in controls if c[1] is cyclic]
        if not subset:
            continue
        m = make_model(binder_len=len(subset[0][0]), cyclic=cyclic, **kw)
        for seq, _, ec50, label in subset:
            r = score_sequence(seq, m, num_models, num_recycles)
            r.update({"label": label, "cyclic": cyclic, "ec50_nM": ec50,
                      "pEC50": -np.log10(ec50 * 1e-9)})
            out.append(r)
            print(f"  scored {label:32s} composite={r['composite']:.3f}")

    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["label", "seq", "cyclic", "ec50_nM",
                                           "pEC50", "plddt", "ptm", "i_ptm",
                                           "composite"])
        w.writeheader()
        for r in out:
            w.writerow({k: r[k] for k in w.fieldnames})
    interpret_controls(out)
    return out


def interpret_controls(rows):
    """Say plainly what the control scores mean for trusting the ranking."""
    print("\n" + "=" * 74)
    print("PHASE 0 RESULT - does composite score track measured activity?")
    print("=" * 74)
    print(f"{'peptide':34s} {'topol':7s} {'EC50 nM':>9s} {'pLDDT':>6s} "
          f"{'ipTM':>6s} {'comp':>6s}")
    for r in sorted(rows, key=lambda r: r["ec50_nM"]):
        print(f"{r['label']:34s} {'cyclic' if r['cyclic'] else 'linear':7s} "
              f"{r['ec50_nM']:9.1f} {r['plddt']:6.3f} {r['i_ptm']:6.3f} "
              f"{r['composite']:6.3f}")

    cyc = [r for r in rows if r["cyclic"]]
    lin = [r for r in rows if not r["cyclic"]]

    print("\nTEST 1 - same sequence, cyclic vs linear (>150x activity gap):")
    if cyc and lin:
        c = next((r for r in cyc if r["seq"] == lin[0]["seq"]), None)
        if c:
            d = c["composite"] - lin[0]["composite"]
            print(f"  cyclic {c['composite']:.3f}  vs  linear {lin[0]['composite']:.3f}"
                  f"   delta = {d:+.3f}")
            if d > 0.05:
                print("  -> composite DOES favour the active topology. Some signal.")
            elif d < -0.05:
                print("  -> composite favours the INACTIVE form. Score is anti-correlated;")
                print("     do not let it drive selection toward linear designs.")
            else:
                print("  -> composite is BLIND to a >150-fold activity difference.")
                print("     It measures pocket binding, not activation. Rank with it")
                print("     only within a topology you chose on biological grounds.")

    print("\nTEST 2 - do the 3 cyclic actives rank in potency order?")
    if len(cyc) >= 3:
        by_pot = [r["label"] for r in sorted(cyc, key=lambda r: r["ec50_nM"])]
        by_sc  = [r["label"] for r in sorted(cyc, key=lambda r: -r["composite"])]
        print(f"  by potency:   {' > '.join(by_pot)}")
        print(f"  by composite: {' > '.join(by_sc)}")
        print(f"  {'MATCH' if by_pot == by_sc else 'MISMATCH'}"
              "   (n=3: indicative only, not statistically meaningful)")

    print("\nWHAT THIS CHANGES:")
    print("  Phase 2 ranks designs by composite. These controls tell you whether")
    print("  that ranking reflects activity or only pocket occupancy. Either way")
    print("  you still rank by it - but the answer sets how much weight the")
    print("  ranking deserves versus simply synthesising a diverse sample.")
    print("=" * 74)


def merge_shards(pattern="designs_shard*.csv", archive=True):
    """Route shard rows into the right per-class file, then archive the shards."""
    import glob, shutil
    buckets = {}
    for f in sorted(glob.glob(pattern)):
        for r in csv.DictReader(open(f)):
            key = (int(r["binder_len"]), r["cyclic"] == "True")
            buckets.setdefault(key, []).append(r)

    total = 0
    for (L, cyc), rows in sorted(buckets.items()):
        dest = class_csv(L, cyc)
        have = set()
        if os.path.isfile(dest):
            have = {r["seed"] for r in csv.DictReader(open(dest))}
        is_new = not os.path.isfile(dest)
        added = 0
        with open(dest, "a", newline="") as out:
            w = csv.DictWriter(out, fieldnames=FIELDS)
            if is_new:
                w.writeheader()
            for r in rows:
                if r["seed"] in have:
                    continue
                have.add(r["seed"]); added += 1
                w.writerow({c: r.get(c, "") for c in FIELDS})
        total += added
        print(f"  {dest}: +{added} (now {len(have)})")

    if archive and total >= 0:
        os.makedirs("shards_done", exist_ok=True)
        for f in glob.glob(pattern):
            shutil.move(f, os.path.join("shards_done", os.path.basename(f)))
        print("  shard files moved to shards_done/")
    print(f"merged {total} new design(s)")
    return summarise(top=10)


# ---------------------------------------------------------------------------
# Cyclisation filtering and rotation  (Moller et al., Methods lines 503-505)
#
#   "these cyclic designs were filtered based on sequences containing at least
#    one alanine as the head-to-tail N-acyl-N'-methylacylurea (MeNbz) linker
#    chemistry required an alanine for cyclization. The sequences were
#    rotationally aligned to obtain an alanine at position 1."
#
# This is a SELECTION step, not a design step: it decides which cyclic designs
# can actually be made in the lab, and how to write them down. Run it on
# finished designs, before picking peptides for synthesis.
# ---------------------------------------------------------------------------

def cyclisable(seq):
    """True if this cyclic design can be closed with MeNbz chemistry."""
    return "A" in seq


def rotate_to_ala(seq, occurrence=0):
    """Rotate a head-to-tail cyclic sequence so an alanine sits at position 1.

    A head-to-tail cyclic peptide is a ring: rotating the sequence relabels
    where you start reading, it does NOT change the molecule. ABCDA and ADABC
    are the same ring. The paper rotates so that position 1 is the alanine
    used as the cyclisation junction.

    occurrence : which alanine to bring to the front when there are several.
    """
    idx = [i for i, c in enumerate(seq) if c == "A"]
    if not idx:
        raise ValueError(f"no alanine in {seq!r} - not cyclisable")
    i = idx[min(occurrence, len(idx) - 1)]
    return seq[i:] + seq[:i]


def ring_key(seq):
    """Canonical form of a cyclic sequence: the alphabetically first rotation.

    Two designs that are the same ring written from different start points
    give the same key, so this catches duplicates that a plain string
    comparison would miss.
    """
    return min(seq[i:] + seq[:i] for i in range(len(seq)))


def load_class(binder_len, cyclic, source=".", verbose=False):
    """Every design of one class, gathered from all CSVs in `source`.

    Reads any CSV in the folder whose rows match this (length, geometry) -
    so designs_cyc16.csv and rescored_cyc16.csv are combined without you
    having to merge them first. Duplicate seeds are kept once; the first
    file to supply a seed wins, and files are read in alphabetical order so
    designs_* takes precedence over rescored_*.
    """
    import glob
    want_len, want_cyc = str(binder_len), str(bool(cyclic))
    seen, rows, per_file = set(), [], []
    for path in sorted(glob.glob(os.path.join(source, "*.csv"))):
        # Never read our own output back in as if it were design data.
        if os.path.basename(path).startswith(("synthesis_", "selected_")):
            continue
        try:
            got = list(csv.DictReader(open(path)))
        except Exception as e:
            per_file.append((os.path.basename(path), 0, f"unreadable: {e}"))
            continue
        added = 0
        for r in got:
            if r.get("binder_len") != want_len or r.get("cyclic") != want_cyc:
                continue
            s = r.get("seq") or ""
            if not s or "\x00" in s or len(s) != int(binder_len):
                continue                      # skip corrupted rows
            try:
                float(r.get("composite", ""))
            except (TypeError, ValueError):
                continue                      # unscored row - cannot rank it
            if r["seed"] in seen:
                continue
            seen.add(r["seed"]); rows.append(r); added += 1
        if added:
            per_file.append((os.path.basename(path), added, ""))
    if verbose and per_file:
        for name, n, note in per_file:
            print(f"      {name:28s} +{n:5d} {note}")
    return rows


def select_for_synthesis(lengths=(13, 16), n_per_length=92, prefix="designs",
                         out="synthesis_list.csv", verbose=True, source=None):
    """Apply the paper's cyclic selection: filter, rotate, rank, take the top N.

    Mirrors Moller et al.: 92 per length for 13 and 16 -> 184 peptides.
    Writes a CSV with the rotated sequence in `seq_rotated`, ready to order.
    """
    rows, report = [], []
    for L in lengths:
        if source:
            if verbose:
                print(f"  len {L}: reading from {source}/")
            all_rows = load_class(L, True, source, verbose=verbose)
        else:
            path = class_csv(L, cyclic=True, prefix=prefix)
            if not os.path.isfile(path):
                report.append((L, 0, 0, 0, 0, f"{path} not found"))
                continue
            all_rows = list(csv.DictReader(open(path)))
        if not all_rows:
            report.append((L, 0, 0, 0, 0, "no rows found"))
            continue

        keep = [r for r in all_rows if cyclisable(r["seq"])]
        dropped = len(all_rows) - len(keep)

        # collapse designs that are the same ring written differently
        seen, uniq = set(), []
        for r in keep:
            k = ring_key(r["seq"])
            if k in seen:
                continue
            seen.add(k)
            uniq.append(r)
        dupes = len(keep) - len(uniq)

        for r in uniq:
            r["seq_rotated"] = rotate_to_ala(r["seq"])
        uniq.sort(key=lambda r: float(r["composite"]), reverse=True)
        picked = uniq[:n_per_length]
        rows.extend(picked)
        report.append((L, len(all_rows), dropped, dupes, len(picked), ""))

    if verbose:
        print(f"{'len':>4}{'designs':>9}{'no Ala':>8}{'dup rings':>11}"
              f"{'selected':>10}   note")
        print("-" * 60)
        for L, tot, dropped, dupes, sel, note in report:
            pct = f"{dropped/tot*100:.0f}%" if tot else "-"
            print(f"{L:>4}{tot:>9}{dropped:>5} ({pct:>3}){dupes:>11}{sel:>10}   {note}")

    if rows:
        rows.sort(key=lambda r: float(r["composite"]), reverse=True)
        cols = FIELDS + ["seq_rotated"]
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        if verbose:
            print(f"\nwrote {len(rows)} peptide(s) to {out}")
            print("\ntop 5 by composite score:")
            for r in rows[:5]:
                print(f"  {r['seq']}  ->  {r['seq_rotated']}  "
                      f"comp={float(r['composite']):.3f}  len={r['binder_len']}")
    return rows


# ---------------------------------------------------------------------------
# Full synthesis library  (Moller et al., Methods lines 506-514)
#
#   cyclic : top 92 of length 13 + top 92 of length 16        = 184
#            + 3 scrambled negative controls per length       =   6
#                                                               ---
#                                                               190
#   linear : top 189 across lengths 8, 10, 11, 12, same score  = 189
# ---------------------------------------------------------------------------

def scramble(seq, rng):
    """A sequence-rearranged control: same residues, shuffled order.

    Keeps composition (and therefore charge, hydrophobicity, and any
    alanine needed for cyclisation) while destroying the designed order.
    That is what makes it a negative control rather than just a random peptide.
    """
    chars = list(seq)
    for _ in range(100):
        rng.shuffle(chars)
        out = "".join(chars)
        if out != seq:
            return out
    return out


def make_library(source=None, out_dir=".", n_cyclic=92, n_linear=189,
                 n_controls=3, control_seed=0, verbose=True,
                 linear_per_length=True):
    """Build the full peptide order list, cyclic and linear.

    Writes synthesis_cyclic.csv, synthesis_linear.csv and synthesis_all.csv.
    Every row carries `kind` (design | control) and, for cyclic peptides,
    `seq_order` - the rotated form to put on the order form.
    """
    import random
    rng = random.Random(control_seed)
    out_rows = []

    # ---------------- cyclic ----------------
    cyc, ring_seen = [], set()
    for L in (13, 16):
        rows = (load_class(L, True, source) if source
                else list(csv.DictReader(open(class_csv(L, True)))))
        ok = [r for r in rows if cyclisable(r["seq"])]
        uniq = []
        for r in ok:
            k = ring_key(r["seq"])
            if k in ring_seen:
                continue
            ring_seen.add(k); uniq.append(r)
        uniq.sort(key=lambda r: float(r["composite"]), reverse=True)
        picked = uniq[:n_cyclic]
        for rank, r in enumerate(picked, 1):
            r = dict(r)
            r.update(kind="design", rank=rank,
                     seq_order=rotate_to_ala(r["seq"]))
            cyc.append(r)

        # negative controls: scramble the top n_controls designs of this length
        made = 0
        for parent in picked:
            if made >= n_controls:
                break
            for _ in range(200):
                s = scramble(parent["seq"], rng)
                if not cyclisable(s) or ring_key(s) in ring_seen:
                    continue
                ring_seen.add(ring_key(s))
                cyc.append({**{c: "" for c in FIELDS},
                            "binder_len": str(L), "cyclic": "True",
                            "seq": s, "composite": "",
                            "kind": "control", "rank": "",
                            "seq_order": rotate_to_ala(s),
                            "parent_seed": parent["seed"]})
                made += 1
                break
        if verbose:
            print(f"  cyclic {L}: {len(rows):5d} designs -> {len(ok):5d} with Ala "
                  f"-> {len(picked):3d} selected + {made} control(s)")

    # ---------------- linear ----------------
    LIN_LENGTHS = (8, 10, 11, 12)
    per_len = {}
    for L in LIN_LENGTHS:
        rows = (load_class(L, False, source) if source
                else list(csv.DictReader(open(class_csv(L, False)))))
        seen_seq, uniq = set(), []
        for r in rows:
            if r["seq"] in seen_seq:
                continue
            seen_seq.add(r["seq"]); uniq.append(r)
        uniq.sort(key=lambda r: float(r["composite"]), reverse=True)
        per_len[L] = uniq

    if linear_per_length:
        # Even quota per length. A single pooled ranking excludes the short
        # peptides entirely - 8-mers make fewer contacts and so score lower,
        # which is a property of the length, not evidence they are worse
        # binders. A quota keeps every designed length in the assay.
        base, extra = divmod(n_linear, len(LIN_LENGTHS))
        quota = {L: base + (1 if i < extra else 0)
                 for i, L in enumerate(LIN_LENGTHS)}
        chosen = []
        for L in LIN_LENGTHS:
            chosen.extend(per_len[L][:quota[L]])
            if verbose:
                got = min(quota[L], len(per_len[L]))
                print(f"  linear {L}: {len(per_len[L]):5d} designs -> {got:3d} selected "
                      f"(quota {quota[L]})")
        chosen.sort(key=lambda r: float(r["composite"]), reverse=True)
    else:
        chosen = [r for L in LIN_LENGTHS for r in per_len[L]]
        chosen.sort(key=lambda r: float(r["composite"]), reverse=True)
        chosen = chosen[:n_linear]
        if verbose:
            for L in LIN_LENGTHS:
                print(f"  linear {L}: {len(per_len[L]):5d} designs")

    lin = []
    for rank, r in enumerate(chosen, 1):
        r = dict(r)
        r.update(kind="design", rank=rank, seq_order=r["seq"])
        lin.append(r)

    cols = FIELDS + ["kind", "rank", "seq_order", "parent_seed"]

    def write(path, rows):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in cols})
        return path

    pc = write(os.path.join(out_dir, "synthesis_cyclic.csv"), cyc)
    pl = write(os.path.join(out_dir, "synthesis_linear.csv"), lin)
    pa = write(os.path.join(out_dir, "synthesis_all.csv"), cyc + lin)

    if verbose:
        nd = sum(1 for r in cyc if r["kind"] == "design")
        nc = len(cyc) - nd
        print(f"\n  cyclic library : {nd} designs + {nc} controls = {len(cyc)}")
        print(f"  linear library : {len(lin)}")
        by = {}
        for r in lin:
            by[r["binder_len"]] = by.get(r["binder_len"], 0) + 1
        print("    linear by length:", ", ".join(f"{k}:{v}" for k, v in sorted(by.items(), key=lambda x: int(x[0]))))
        print(f"  TOTAL to synthesise: {len(cyc) + len(lin)}")
        print(f"\n  wrote {pc}\n        {pl}\n        {pa}")
    return cyc, lin
