"""The validation report's analyses, repeated on the cyclic 4-mer library (SICLOPPS rules).

    cd src ; python validate_4mers.py            # everything -> ../figures/cyc4/ + summary_4mer.txt

Reads  ../data/cyc4_library/designs_cyc4.csv, permodel_cyc4.csv
       ../library_pdbs/cyc4/*.pdb        (model 1; optional, not in the repository)
       ../library_pdbs/cyc4_m2/*.pdb     (model 2; optional)
Reuses the structure helpers of validate_pipeline.py (contacts, numbering) unchanged.

Each analysis keeps the report's number and question, adapted where the 4-mer rules differ from the
paper's (residue 1 in C/S/T instead of the Ala rule, Cys/Met allowed, no assay data, one length).
Not repeatable: Fig 6 (score vs potency: needs assay data) and the cyclic-vs-linear part of Fig 5.
"""
import os, sys, csv, glob, re, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate_pipeline as V
import mc4r_helpers as H

ROOT = os.path.dirname(HERE)
LIB = os.path.join(ROOT, "data", "cyc4_library")
PDB1 = os.path.join(ROOT, "library_pdbs", "cyc4")
TARGET = os.path.join(ROOT, "structures", "6w25_claude_cropped_140.pdb")
OUT = os.path.join(ROOT, "figures", "cyc4")
os.makedirs(OUT, exist_ok=True)
V.FIGDIR = OUT                                   # the report's own helpers save here
AA = V.AA
LOG = []


def say(s=""):
    print(s); LOG.append(s)


def banner(n, title, q):
    say("\n" + "=" * 74); say(f"FIGURE {n}: {title}"); say(f"QUESTION: {q}"); say("=" * 74)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight"); plt.close(fig)
    say(f"   saved -> figures/cyc4/{name}")


# ------------------------------------------------------------------ data
D = list(csv.DictReader(open(os.path.join(LIB, "designs_cyc4.csv"))))
for r in D:
    for k in ("plddt", "ptm", "i_ptm", "composite", "seconds"):
        r[k] = float(r[k])
    r["seed"] = int(r["seed"])
PM = {int(r["seed"]): {k: float(v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(LIB, "permodel_cyc4.csv")))}
D.sort(key=lambda r: r["seed"])
N = len(D)
REF = V.load()                                   # the paper-faithful 13/16-mer campaign, for context only
REF_CYC = [r for t in V.CYC for r in REF.get("cyc" + str(t), [])]
fn = lambda r: f"cyc4_seed{r['seed']:05d}.pdb"
HAVE_M1 = os.path.isdir(PDB1)
HAVE_M2 = os.path.isdir(PDB1 + "_m2") and len(os.listdir(PDB1 + "_m2")) > 0
say(f"4-MER LIBRARY: {N} designs, {len({r['seq'] for r in D})} distinct sequences; "
    f"reference campaign {len(REF_CYC):,} cyclic 13/16-mers; model-1 PDBs: {'yes' if HAVE_M1 else 'NO'}; "
    f"model-2 PDBs: {'yes' if HAVE_M2 else 'NOT DOWNLOADED'}")


# ------------------------------------------------------------------ 1
def fig1():
    banner(1, "Amino acid usage", "Paper: rm_aa='C,M'. Ours: residue 1 only C/S/T, Cys and Met FREE at 2..4. Are the rules obeyed, and is the usage varied?")
    pos = np.zeros((4, 20))
    for r in D:
        for i, c in enumerate(r["seq"]):
            pos[i, AA.index(c)] += 1
    tot = pos.sum(0)
    say(f"\n   residue 1 : " + ", ".join(f"{a} {int(pos[0, AA.index(a)])}" for a in AA if pos[0, AA.index(a)]))
    bad = [r["seq"] for r in D if r["seq"][0] not in "CST"]
    say(f"   VERDICT residue 1 in C/S/T: {'PASS - all designs' if not bad else 'FAIL ' + str(bad[:3])}")
    c_in = sum("C" in r["seq"][1:] for r in D); m_in = sum("M" in r["seq"][1:] for r in D)
    say(f"   Cys at positions 2-4: {c_in} designs; Met at positions 2-4: {m_in} designs (allowed here; the paper excluded both)")
    top = tot.argsort()[::-1][:6]
    say("   most used residues overall: " + ", ".join(f"{AA[i]} {tot[i] / tot.sum() * 100:.0f}%" for i in top))
    say(f"   residues never used: {''.join(a for a in AA if tot[AA.index(a)] == 0)}")
    say("\n   LOOK FOR: positions 2-4 spread over many residues. A few tall bars = the design loop collapsed onto a narrow vocabulary.")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
    ax[0].bar(list(AA), tot / tot.sum() * 100, color="#4a7ba7"); ax[0].axhline(5, ls="--", c="grey", lw=1, label="even use of 20")
    ax[0].set_ylabel("% of all residues"); ax[0].set_title("usage over all positions"); ax[0].legend(fontsize=8)
    im = ax[1].imshow(pos / pos.sum(1, keepdims=True) * 100, aspect="auto", cmap="Blues")
    ax[1].set_xticks(range(20)); ax[1].set_xticklabels(list(AA)); ax[1].set_yticks(range(4)); ax[1].set_yticklabels(["res 1", "res 2", "res 3", "res 4"])
    ax[1].set_title("% per position"); fig.colorbar(im, ax=ax[1])
    save(fig, "01_residue_usage.png")


# ------------------------------------------------------------------ 2
def fig2():
    banner(2, "Score landscape (paper Fig 1b/c)", "Where do the 4-mer scores sit relative to the paper-faithful 13/16-mer cyclic campaign?")
    x, y = np.array([r["plddt"] * 100 for r in D]), np.array([r["i_ptm"] for r in D])
    rx, ry = np.array([r["plddt"] * 100 for r in REF_CYC]), np.array([r["i_ptm"] for r in REF_CYC])
    comp = np.array([r["composite"] for r in D]); rcomp = np.array([r["composite"] for r in REF_CYC])
    say(f"\n   4-mers : pLDDT median {np.median(x):.0f}, ipTM median {np.median(y):.2f}, composite median {np.median(comp):.3f}, max {comp.max():.3f}")
    say(f"   13/16  : pLDDT median {np.median(rx):.0f}, ipTM median {np.median(ry):.2f}, composite median {np.median(rcomp):.3f}, max {rcomp.max():.3f}")
    say(f"   share of 4-mers above the 13/16-mer median composite: {(comp > np.median(rcomp)).mean() * 100:.1f}%")
    say("   CAUTION: pLDDT is averaged over the binder only, so it is naturally lower for 4 residues; do not compare composites across lengths (the pilot notes say the same).")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].scatter(rx, ry, s=6, alpha=.15, c="#999", edgecolors="none", label=f"cyclic 13/16-mer (n={len(rx):,})")
    ax[0].scatter(x, y, s=14, alpha=.5, c="#c0392b", edgecolors="none", label=f"cyclic 4-mer (n={N})")
    ax[0].set_xlim(10, 100); ax[0].set_ylim(0, 1); ax[0].set_xlabel("pLDDT"); ax[0].set_ylabel("ipTM"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.2)
    ax[1].hist(rcomp, bins=40, range=(0, .8), color="#999", alpha=.6, density=True, label="13/16-mer"); ax[1].hist(comp, bins=40, range=(0, .8), color="#c0392b", alpha=.6, density=True, label="4-mer")
    ax[1].set_xlabel("composite = pLDDT x ipTM"); ax[1].set_ylabel("density"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.2)
    save(fig, "02_score_landscape.png")


# ------------------------------------------------------------------ 3
def fig3():
    banner(3, "Cyclisation feasibility", "Paper: >=1 Ala so MeNbz chemistry can close the ring. Ours (SICLOPPS): residue 1 must be Cys/Ser/Thr. Does every design qualify?")
    ok = sum(r["seq"][0] in "CST" for r in D)
    say(f"\n   {ok}/{N} designs ({ok / N * 100:.0f}%) have C/S/T at residue 1 - by construction (a logit bias), so this is a rule check, not a result.")
    c1 = collections.Counter(r["seq"][0] for r in D)
    say("   residue 1: " + ", ".join(f"{k} {v} ({v / N * 100:.0f}%)" for k, v in c1.most_common()))
    say("   Cys elsewhere could also take part in disulfide chemistry; designs with Cys at positions 2-4: "
        f"{sum('C' in r['seq'][1:] for r in D)}")
    say("\n   LOOK FOR: 100% pass. The skew towards C (not S/T) comes from the optimiser's preference, not from the rule.")
    fig, ax = plt.subplots(figsize=(4.5, 3.6)); ax.bar(list(c1), list(c1.values()), color="#4a7ba7"); ax.set_ylabel("designs"); ax.set_title("residue 1 (rule: C/S/T)")
    save(fig, "03_residue1_rule.png")


# ------------------------------------------------------------------ 4
def ring_pairs(s):
    s = s + s[0]; return [s[i:i + 2] for i in range(len(s) - 1)]


def fig4(top_frac=.05):
    banner(4, "The WR sub-motif", "Paper: reversed WR enriched 16-fold in ACTIVE cyclic hits. Is it enriched in our high-scoring 4-mers?")
    rows = sorted(D, key=lambda r: -r["composite"]); n = max(1, int(N * top_frac)); top, rest = rows[:n], rows[n:]
    say(f"\n   top {top_frac * 100:.0f}% = {n} designs, background {len(rest)}. CAUTION: no assay data, so this is top-SCORING vs rest, a weaker test than the paper's.")
    rate = lambda rs, p: sum(p in ring_pairs(r["seq"]) for r in rs) / len(rs)
    pairs = ["WR", "RW", "WK", "KW"]; enr = []
    for p in pairs:
        a, b = rate(top, p), rate(rest, p); enr.append(a / b if b else float("nan"))
        say(f"   {p}: top {a * 100:5.1f}%  background {b * 100:5.1f}%  enrichment {enr[-1]:.2f}x")
    nW = sum("W" in r["seq"] for r in D)
    say(f"   designs containing W at all: {nW} of {N}. A motif that needs W cannot be tested if W is almost never chosen.")
    ctop = collections.Counter(p for r in top for p in set(ring_pairs(r["seq"]))).most_common(5)
    say("   commonest ring pairs in the top set: " + ", ".join(f"{p} {c}/{n}" for p, c in ctop))
    fig, ax = plt.subplots(figsize=(5, 3.8)); ax.bar(pairs, [0 if np.isnan(e) else e for e in enr], color=["#c0392b" if p == "WR" else "#9ab" for p in pairs])
    ax.axhline(1, ls="--", c="k", lw=1); ax.set_ylabel("enrichment, top 5% vs rest"); ax.set_title("WR-type dipeptides in 4-mer rings")
    save(fig, "04_wr_motif.png")


# ------------------------------------------------------------------ 5
def fig5():
    banner(5, "Score by class", "One geometry and one length here, so 'cyclic vs linear' cannot be repeated. Instead: does the score depend on residue 1 or on the hotspot subset?")
    by1 = collections.defaultdict(list); byh = collections.defaultdict(list)
    for r in D:
        by1[r["seq"][0]].append(r["composite"]); byh[r["hotspots"]].append(r["composite"])
    say("\n   composite by residue 1:")
    for k, v in sorted(by1.items()):
        say(f"     {k}: n={len(v):>3}  median {np.median(v):.3f}  max {max(v):.3f}")
    say("   composite by hotspot subset (one random draw per job):")
    for k, v in sorted(byh.items(), key=lambda kv: -np.median(kv[1])):
        say(f"     {k:<12} n={len(v):>3}  median {np.median(v):.3f}  max {max(v):.3f}")
    meds = [np.median(v) for v in byh.values()]
    say(f"   spread of the subset medians: {min(meds):.3f} to {max(meds):.3f} (the 4-mer composite range is only ~{min(r['composite'] for r in D):.2f}-{max(r['composite'] for r in D):.2f}, so a difference below ~0.01 is small).")
    say("\n   LOOK FOR: subsets with clearly higher scores would mean the random hotspot draw matters. Near-equal medians mean it adds little (the pilot saw the same).")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].boxplot(list(by1.values()), tick_labels=list(by1), patch_artist=True, showfliers=False); ax[0].set_ylabel("composite"); ax[0].set_title("by residue 1")
    order = sorted(byh, key=lambda k: -np.median(byh[k])); ax[1].boxplot([byh[k] for k in order], tick_labels=order, patch_artist=True, showfliers=False)
    ax[1].tick_params(axis="x", rotation=80, labelsize=7); ax[1].set_title("by hotspot subset")
    save(fig, "05_score_by_residue1_and_hotspots.png")


# ------------------------------------------------------------------ 6
def fig6():
    banner(6, "Score versus measured potency", "NOT REPEATABLE: needs cAMP assay data for these peptides, and there is none.")
    say("\n   Nothing was run. When assays exist, V.fig6_score_vs_potency() takes controls.csv-style data. Reminder from the project notes:")
    say("   the composite does NOT predict agonism, so a high score here is not evidence of activity.")


# ------------------------------------------------------------------ 7
def fig7():
    banner(7, "Library size (paper) / duplication (ours)", "Did we get the library we planned, and how many DISTINCT peptides is that?")
    seqs = collections.Counter(r["seq"] for r in D)
    say(f"\n   planned 1000, obtained {N} (20 jobs hit the 4 h walltime); distinct sequences {len(seqs)} ({len(seqs) / N * 100:.0f}% of designs)")
    say("   most repeated: " + ", ".join(f"{s} x{c}" for s, c in seqs.most_common(6)))
    seen, curve = set(), []
    for r in D:
        seen.add(r["seq"]); curve.append(len(seen))
    last = [i for i in range(1, N) if curve[i] > curve[i - 1]]
    say(f"   new distinct sequences found in the last 100 designs (by seed order): {curve[-1] - curve[-101]}; last new one at design #{last[-1] + 1 if last else 1}")
    jobs = collections.defaultdict(set)
    for r in D: jobs[(r["seed"] - 1000) // 50].add(r["seq"])
    allj = set().union(*jobs.values())
    say(f"   distinct per job (50 seeds each): median {np.median([len(v) for v in jobs.values()]):.0f}; union over 20 jobs {len(allj)}")
    # does the SAME sequence always get the SAME score?
    spread = [max(r["composite"] for r in D if r["seq"] == s) - min(r["composite"] for r in D if r["seq"] == s) for s, c in seqs.items() if c >= 5]
    say(f"   same sequence, different design runs: composite range (max-min) median {np.median(spread):.3f} over {len(spread)} sequences seen >=5 times")
    say("\n   LOOK FOR: a curve that keeps rising = more designs give more peptides. A curve that has flattened (as here if so) means further designs mostly repeat known sequences.")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, N + 1), curve, c="#c0392b"); ax[0].set_xlabel("designs (seed order)"); ax[0].set_ylabel("distinct sequences so far"); ax[0].grid(alpha=.2)
    top = seqs.most_common(15); ax[1].barh([s for s, _ in top][::-1], [c for _, c in top][::-1], color="#4a7ba7"); ax[1].set_xlabel("designs with this sequence")
    save(fig, "07_library_diversity.png")


# ------------------------------------------------------------------ 8
def fig8():
    banner(8, "Known-motif panel (paper Fig S2)", "Do any of the paper's HFRW-type motifs occur in our 4-mers?")
    uniq = {r["seq"]: r for r in D}
    say(f"\n   {len(uniq)} distinct 4-mer rings, {N} designs. Each motif is 4 residues (X = any), searched around the ring.")
    say(f"   {'motif':<7}{'distinct rings':>16}{'all designs':>13}{'reversed (rings)':>18}{'paper fwd/rev':>15}")
    for m in [m for _, g in V.S2_GROUPS for m in g]:
        a = sum(V._ring_has(s, m) for s in uniq); b = sum(V._ring_has(r["seq"], m) for r in D)
        rv = sum(V._ring_has(s, m[::-1]) for s in uniq)
        say(f"   {m:<7}{a:>16}{b:>13}{rv:>18}{str(V.PAPER_S2[m]):>15}")
    say("   CAUTION: the paper's counts come from active peptides of 13-16 residues; a 4-mer ring cannot hold much beyond one 4-residue motif and mostly lacks H and W, so zeros are expected.")


# ------------------------------------------------------------------ 9 / 10 structures
def structure_views():
    if not HAVE_M1:
        return None
    by_hot = collections.defaultdict(list)
    for r in D:
        p = os.path.join(PDB1, fn(r))
        if os.path.isfile(p): by_hot[r["hotspots"]].append(p)
    views = {"model1"}
    if HAVE_M2: views |= {"model2", "consensus", "union"}
    out = {v: [] for v in views}
    for hs, files in by_hot.items():
        hot = tuple(int(x) for x in hs.split(","))
        for v in views:
            for e in V._analyse_structures(files, H.POCKET_RES, target=TARGET, view=v, hotspots=hot):
                e["n_hot"] = len(e["orig"] & set(hot)); e["seed"] = int(re.search(r"seed(\d+)", e["path"]).group(1)); out[v].append(e)
    return out


def fig9(S):
    banner(9, "Pocket geometry (paper Fig S1)", "Do the 4-mers sit in the orthosteric pocket and touch the hotspots they were steered at?")
    if S is None:
        say("\n   model-1 PDBs not found locally; nothing run."); return
    say(f"\n   {'view':<10}{'n':>5}{'pocket cov':>12}{'in pocket':>11}{'>=1 hotspot':>13}{'hotspots touched (of 3)':>25}{'contacts':>10}")
    for v in ("model1", "model2", "consensus", "union"):
        if v not in S: continue
        r = S[v]
        say(f"   {v:<10}{len(r):>5}{np.mean([x['pocket_cov'] for x in r]) * 100:>11.0f}%{np.mean([x['pocket_frac'] for x in r]) * 100:>10.0f}%"
            f"{np.mean([x['hotspot'] for x in r]) * 100:>12.0f}%{np.mean([x['n_hot'] for x in r]):>25.2f}{np.mean([x['n_contacts'] for x in r]):>10.1f}")
    if not HAVE_M2: say("   (model 2 / consensus / union views need the cyc4_m2 folder: not downloaded yet)")
    say("   pocket cov = share of the 20 canonical pocket residues touched (<4 A); in pocket = share of the design's receptor contacts that are pocket residues.")
    say("   LOOK FOR: 'in pocket' well above 50% and several hotspots touched. The pilot (20 designs) saw ~1.25 of 3 hotspots touched; a random hotspot draw that is mostly ignored adds little.")
    import itertools
    r = S["model1"]
    subsets = list(itertools.combinations(H.HOTSPOT_POOL, 3))
    tch = np.array([x["n_hot"] for x in r])
    allt = np.array([[len(x["orig"] & set(sub)) for sub in subsets] for x in r])
    say(f"\n   STEERING CONTROL: did the designs touch THEIR chosen hotspots more than a random 3-of-7 subset would be touched?")
    say(f"   chosen subset: {tch.mean():.2f} of 3 touched, >=1 touched in {(tch >= 1).mean() * 100:.0f}% of designs")
    say(f"   same designs vs all 35 possible subsets: {allt.mean():.2f} of 3 touched, >=1 in {(allt >= 1).mean() * 100:.0f}%")
    say(f"   -> difference chosen minus average-subset: {tch.mean() - allt.mean():+.2f} hotspots. A value near 0 means the hotspot choice did not steer the design.")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].hist([x["pocket_cov"] * 100 for x in r], bins=15, color="#4a7ba7"); ax[0].set_xlabel("% of 20 pocket residues contacted")
    ax[1].hist([x["pocket_frac"] * 100 for x in r], bins=15, color="#4a7ba7"); ax[1].set_xlabel("% of contacts that are pocket residues")
    ax[2].bar(range(4), [np.mean([x["n_hot"] == k for x in r]) * 100 for k in range(4)], color="#c0392b"); ax[2].set_xticks(range(4)); ax[2].set_xlabel("hotspots touched (of the 3 chosen)"); ax[2].set_ylabel("% of designs")
    save(fig, "09_pocket_geometry.png")


def fig10(S):
    banner(10, "Binding modes (paper Fig S3)", "Do the 4-mers engage the pocket in several distinct ways?")
    if S is None:
        say("\n   model-1 PDBs not found locally; nothing run."); return
    from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
    from scipy.spatial.distance import pdist
    say("\n   Method (paper's S3): binary vector of contacted receptor residues (<4 A), Hamming distance, average linkage, cut at 10.")
    best = {}
    for e in S["model1"]:
        s = next(r for r in D if r["seed"] == e["seed"]); e["seq"] = s["seq"]; e["comp"] = s["composite"]
        if s["seq"] not in best or e["comp"] > best[s["seq"]]["comp"]: best[s["seq"]] = e
    sets = {"all designs": S["model1"], "best per distinct sequence": list(best.values())}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, (name, r) in zip(ax, sets.items()):
        allres = sorted({x for d in r for x in d["contacts"]}); X = np.array([[1 if q in d["contacts"] else 0 for q in allres] for d in r])
        Z = linkage(pdist(X, "hamming") * X.shape[1], "average"); lab = fcluster(Z, 10, criterion="distance")
        sizes = sorted(collections.Counter(lab).values(), reverse=True)
        say(f"   {name:<28} n={len(r):>4}  clusters at 10: {len(sizes)}   sizes of the largest: {sizes[:6]}   (contacts per design: median {np.median(X.sum(1)):.0f}, vector length {X.shape[1]})")
        say("      sensitivity (cut distance -> clusters): " + ", ".join(f"{c}->{len(set(fcluster(Z, c, criterion='distance')))}" for c in (1, 2, 3, 4, 6, 8)))
        dendrogram(Z, ax=a, no_labels=True, color_threshold=10, above_threshold_color="#888"); a.axhline(10, c="k", ls="--", lw=1)
        a.set_title(f"{name} (n={len(r)}): {len(sizes)} clusters"); a.set_ylabel("Hamming distance")
    say("   CAUTION: the paper's cut of 10 was chosen for larger peptides with many more contacts. A 4-mer touches only ~8 residues, so two designs can differ by at most ~16 and a cut of 10 merges almost everything: the sensitivity line above is the fairer test.")
    say("   LOOK FOR: several clusters = several poses. One giant cluster = the loop collapsed onto one pose. The paper clustered only ACTIVE peptides; this clusters all designs.")
    save(fig, "10_binding_modes.png")


# ------------------------------------------------------------------ 11
def fig11():
    banner(11, "Agreement between AlphaFold's two models", "Do model 1 and model 2 agree on scores, and (if model 2 files are here) on pose and contacts?")
    seeds = [r["seed"] for r in D if r["seed"] in PM]
    pl1 = np.array([PM[s]["plddt_m1"] for s in seeds]); pl2 = np.array([PM[s]["plddt_m2"] for s in seeds])
    ip1 = np.array([PM[s]["iptm_m1"] for s in seeds]); ip2 = np.array([PM[s]["iptm_m2"] for s in seeds])
    c1, c2 = pl1 * ip1, pl2 * ip2
    say(f"\n   scores of the two models, {len(seeds)} designs (averaged scores in the other figures):")
    say(f"   ipTM : mean |m1-m2| {np.abs(ip1 - ip2).mean():.3f}; {(np.abs(ip1 - ip2) > 0.2).sum()} designs differ by more than 0.2; correlation r={np.corrcoef(ip1, ip2)[0, 1]:.2f}")
    say(f"   pLDDT: mean |m1-m2| {np.abs(pl1 - pl2).mean() * 100:.1f} points; r={np.corrcoef(pl1, pl2)[0, 1]:.2f}")
    r12 = np.corrcoef(c1, c2)[0, 1]; top1 = set(np.argsort(-c1)[:27]); top2 = set(np.argsort(-c2)[:27])
    say(f"   composite: r={r12:.2f}; the top-27 designs by model 1 and by model 2 share {len(top1 & top2)} designs")
    byseq = collections.defaultdict(list)
    for sd, a1, a2 in zip(seeds, c1, c2): byseq[next(r["seq"] for r in D if r["seed"] == sd)].append((a1, a2))
    m1s = np.array([np.mean([v[0] for v in vs]) for vs in byseq.values()]); m2s = np.array([np.mean([v[1] for v in vs]) for vs in byseq.values()])
    say(f"   at the level of the {len(byseq)} DISTINCT sequences (identical sequences score identically, so this is the effective sample): composite r={np.corrcoef(m1s, m2s)[0, 1]:.2f}")
    say(f"   spread of the composite across designs: model 1 {c1.min():.2f}-{c1.max():.2f}, model 2 {c2.min():.2f}-{c2.max():.2f} (a narrow range makes correlations fragile)")
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, (x, y, nm) in zip(ax, ((ip1, ip2, "ipTM"), (pl1 * 100, pl2 * 100, "pLDDT"))):
        a.scatter(x, y, s=10, alpha=.4, c="#35618f", edgecolors="none"); lim = (0, 1) if nm == "ipTM" else (0, 100); a.plot(lim, lim, "k--", lw=.8)
        a.set_xlabel(f"{nm}, model 1"); a.set_ylabel(f"{nm}, model 2"); a.grid(alpha=.2)
    save(fig, "11a_model_scores.png")
    if HAVE_M2:
        say("\n   structures (model 1 vs model 2 of the same design):")
        V.fig11_model_agreement(pdb_dirs=[PDB1], permodel=os.path.join(LIB, "permodel_cyc4.csv"))
    else:
        say("\n   Model-2 structure files (cyc4_m2/) are not included: the pose/contact comparison is NOT run.")


# ------------------------------------------------------------------ 12 (extra)
def fig12():
    banner(12, "Extra: time per design", "How long did each design take, per job? (relevant to the A100 slowdown)")
    jobs = collections.defaultdict(list)
    for r in D: jobs[(r["seed"] - 1000) // 50].append(r["seconds"] / 60)
    say("\n   job  designs  median min/design")
    for j in sorted(jobs): say(f"   {j:>3}  {len(jobs[j]):>7}  {np.median(jobs[j]):>8.1f}")
    allm = [m for v in jobs.values() for m in v]
    say(f"   all: median {np.median(allm):.1f} min, 10th-90th percentile {np.percentile(allm, 10):.1f}-{np.percentile(allm, 90):.1f}  (canary on the same partition: 2.1)")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].boxplot([jobs[j] for j in sorted(jobs)], tick_labels=sorted(jobs), showfliers=False); ax[0].set_xlabel("job (50 seeds each)"); ax[0].set_ylabel("min per design"); ax[0].axhline(2.1, c="r", ls="--", lw=1)
    ax[1].hist(allm, bins=30, color="#4a7ba7"); ax[1].set_xlabel("min per design")
    save(fig, "12_time_per_design.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8()
    S = structure_views(); fig9(S); fig10(S); fig11(); fig12()
    open(os.path.join(OUT, "summary_4mer.txt"), "w").write("\n".join(LOG) + "\n")
    print(f"\ndone - figures and summary_4mer.txt in {OUT}")
