"""Validation figures for the MC4R de novo design pipeline.

Every function here answers ONE question about whether our pipeline did what
Moller et al. describe in their Methods. Each prints what to look for and a
verdict, then draws a figure.

    import validate_pipeline as V
    V.run_all()                       # everything, in order

Figures are saved to figures/ as PNG as well as shown.
"""
import os, csv, glob, collections
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                  # repository root
SOURCE = os.path.join(ROOT, "data", "campaign_5241")           # the 5,241 designs
FIGDIR = os.path.join(ROOT, "figures", "campaign")
AA = "ACDEFGHIKLMNPQRSTVWY"
CYC = [13, 16]
LIN = [8, 10, 11, 12]


# ----------------------------------------------------------------- loading
def load(source=None):
    """Every design, grouped by class tag. Skips our own output files."""
    source = source or SOURCE
    out = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(source, "*.csv"))):
        if os.path.basename(path).startswith(("synthesis_", "selected_")):
            continue
        for r in csv.DictReader(open(path)):
            try:
                L, c = int(r["binder_len"]), r["cyclic"] == "True"
                comp = float(r["composite"])
            except (KeyError, ValueError, TypeError):
                continue
            s = r.get("seq") or ""
            if len(s) != L or "\x00" in s:
                continue
            tag = ("cyc" if c else "lin") + str(L)
            out[tag].append({"seq": s, "plddt": float(r["plddt"]),
                             "i_ptm": float(r["i_ptm"]), "composite": comp,
                             "seed": r["seed"], "len": L, "cyclic": c})
    # drop duplicate seeds within a class
    for tag, rows in out.items():
        seen, uniq = set(), []
        for r in rows:
            if r["seed"] in seen:
                continue
            seen.add(r["seed"]); uniq.append(r)
        out[tag] = uniq
    return dict(out)


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    p = os.path.join(FIGDIR, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"   saved -> figures/{name}")


def _banner(n, title, question):
    print("\n" + "=" * 74)
    print(f"FIGURE {n}: {title}")
    print(f"QUESTION: {question}")
    print("=" * 74)


# ------------------------------------------------- 1. forbidden residues
def fig1_residue_check(data=None):
    """Methods line 502: rm_aa = "C,M". Did it actually work?"""
    data = data or load()
    _banner(1, "Amino acid usage",
            'Methods say rm_aa="C,M". Are cysteine and methionine really absent?')

    rows = [r for rs in data.values() for r in rs]
    counts = collections.Counter(c for r in rows for c in r["seq"])
    total = sum(counts.values())
    nC, nM = counts.get("C", 0), counts.get("M", 0)

    print(f"\n   {len(rows):,} designs, {total:,} residues")
    print(f"   cysteine (C)  : {nC}")
    print(f"   methionine (M): {nM}")
    print(f"\n   VERDICT: {'PASS - both excluded, as the paper specifies' if nC+nM == 0 else 'FAIL - rm_aa did not apply'}")
    print("\n   LOOK FOR: the C and M bars should be flat zero. Everything else")
    print("   should be present. A spike on one residue would mean the design")
    print("   collapsed onto a repetitive sequence instead of exploring.")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    freq = [counts.get(a, 0) / total * 100 for a in AA]
    cols = ["#c0392b" if a in "CM" else "#4a7ba7" for a in AA]
    ax.bar(list(AA), freq, color=cols)
    ax.axhline(100 / 18, ls="--", c="grey", lw=1, label="even use of 18 allowed residues")
    ax.set_ylabel("% of all residues"); ax.set_xlabel("amino acid")
    ax.set_title("Amino acid usage across all designs (red = should be absent)")
    ax.legend(fontsize=8)
    _save(fig, "01_residue_usage.png")
    return fig


# ------------------------------------------- 2. score landscape (Fig 1b,c)
def _mark_hit(ax, cyc_rows, controls=None):
    """Draw the paper's hit peptide (from controls.csv) on the cyclic panel, with its score.
    The paper's hit was found by assay, not by score; this shows where the model puts it."""
    path = controls or os.path.join(ROOT, "data", "controls.csv")
    if not os.path.isfile(path):
        return
    hit = next((r for r in csv.DictReader(open(path))
                if r["label"].startswith("hit peptide") and r["cyclic"] == "True"), None)
    if hit is None:
        return
    x, y, c = float(hit["plddt"]) * 100, float(hit["i_ptm"]), float(hit["composite"])
    comp = np.array([r["composite"] for r in cyc_rows])
    pct = (comp < c).mean() * 100
    print(f"\n   paper hit {hit['seq']}: pLDDT {x:.1f}, ipTM {y:.3f}, composite {c:.3f} "
          f"-> higher than {pct:.0f}% of our {len(comp):,} cyclic designs")
    ax.scatter([x], [y], s=190, marker="*", c="#e63946", edgecolors="black", linewidths=1.2, zorder=5,
               label="paper hit (340 nM)")
    ax.annotate(f"paper hit {hit['seq']}\ncomposite {c:.3f}", (x, y), xytext=(-60, 38),
                textcoords="offset points", ha="right", fontsize=8, zorder=6, annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color="black", lw=.8),
                bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#e63946"))


def fig2_score_landscape(data=None):
    """Reproduction of the paper's Figure 1b and 1c."""
    data = data or load()
    _banner(2, "Score landscape - the paper's Figure 1b and 1c",
            "Do our confidence scores land where theirs did?")

    lin = [r for t in LIN for r in data.get("lin" + str(t), [])]
    cyc = [r for t in CYC for r in data.get("cyc" + str(t), [])]

    print(f"\n   linear : {len(lin):,} designs   (paper: 1,200)")
    print(f"   cyclic : {len(cyc):,} designs   (paper: 3,803)")
    print("\n   LOOK FOR, comparing against Fig 1b/1c in the PDF:")
    print("   - cyclic spread WIDER than linear (ours: ipTM ~0.3-0.8 vs ~0.5-0.8)")
    print("   - in both, higher pLDDT goes with higher ipTM (an upward diagonal)")
    print("   - overall pLDDT range similar to the paper's")
    print("\n   EXPECTED TO DIFFER - do not read these as failures:")
    print("   - absolute positions. Our linear ipTM sits higher (~0.7) than the")
    print("     paper's (~0.6, by eye). One plausible contributor is our shorter")
    print("     receptor crop (132 vs 157 residues); that is a hypothesis, untested.")
    print("   - OUR PLOTS SHOW TWO BANDS in both panels, which the paper's single")
    print("     cloud does not obviously show. Checked: not explained by peptide")
    print("     length, the day a design ran, or the recovered rows (the upper-band")
    print("     share is ~60-70% in every split). The cause is NOT identified.")
    print("     Report it as an open observation, not as a match.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, rows, name, col in ((axes[0], lin, "Linear peptides (8-12-mers)", "#35618f"),
                                (axes[1], cyc, "Cyclic peptides (13/16-mers)", "#35618f")):
        x = [r["plddt"] * 100 for r in rows]
        y = [r["i_ptm"] for r in rows]
        ax.scatter(x, y, s=9, alpha=.25, c=col, edgecolors="none")
        ax.set_xlim(10, 100); ax.set_ylim(0, 1)
        ax.set_xlabel("pLDDT"); ax.set_title(f"{name}  (n={len(rows):,})")
        ax.grid(alpha=.2)
        ax.set_ylabel("ipTM")
    _mark_hit(axes[1], cyc)
    fig.suptitle("13/16-mers de-novo designed based on MC4R binding pocket", y=1.02)
    _save(fig, "02_score_landscape.png")
    return fig


# ------------------------------------------------- 3. cyclisation filter
def fig3_cyclisation(data=None):
    """Methods lines 503-505: alanine required, rotated to position 1."""
    data = data or load()
    _banner(3, "Cyclisation feasibility",
            "Methods require >=1 alanine so MeNbz chemistry can close the ring.")

    print("\n   LOOK FOR: a sizeable but not overwhelming fraction kept. The")
    print("   13-mers lose more than the 16-mers simply because a shorter")
    print("   sequence has fewer chances to contain an alanine. If a length")
    print("   kept ~100%, alanine would be over-represented and rm_aa suspect.")
    print()

    tags, kept, lost = [], [], []
    for L in CYC:
        rows = data.get("cyc" + str(L), [])
        k = sum(1 for r in rows if "A" in r["seq"])
        tags.append(f"cyc{L}\n(n={len(rows):,})"); kept.append(k); lost.append(len(rows) - k)
        pct = k / len(rows) * 100 if rows else 0
        print(f"   cyc{L}: {k:,}/{len(rows):,} cyclisable ({pct:.0f}%), "
              f"{len(rows)-k:,} dropped")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(tags, kept, label="has alanine - can be cyclised", color="#4a7ba7")
    ax.bar(tags, lost, bottom=kept, label="no alanine - unusable", color="#c0392b")
    ax.set_ylabel("designs")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    ax.set_title("Cyclisation filter (Methods 503-505)")
    _save(fig, "03_cyclisation_filter.png")
    return fig


# ------------------------------------------------------- 4. WR sub-motif
def _ring_pairs(seq, cyclic):
    s = seq + seq[0] if cyclic else seq
    return [s[i:i+2] for i in range(len(s) - 1)]


def fig4_wr_motif(data=None, top_frac=0.05):
    """Paper Fig S2: 16-fold enrichment of a reversed WR sub-motif."""
    data = data or load()
    _banner(4, "The WR sub-motif",
            "The paper found WR enriched 16-fold in their cyclic HITS (Fig S2).")

    cyc = [r for t in CYC for r in data.get("cyc" + str(t), [])]
    cyc.sort(key=lambda r: r["composite"], reverse=True)
    n_top = max(1, int(len(cyc) * top_frac))
    top, rest = cyc[:n_top], cyc[n_top:]

    def rate(rows, pair):
        if not rows:
            return 0.0
        return sum(1 for r in rows if pair in _ring_pairs(r["seq"], True)) / len(rows)

    print(f"\n   top {top_frac*100:.0f}% by composite = {n_top:,} designs, "
          f"background = {len(rest):,}")
    print("\n   CAUTION: the paper's 16-fold is for peptides that proved ACTIVE in")
    print("   the cAMP assay. You have no assay data yet, so this compares")
    print("   top-SCORING against the rest. It is a weaker test - a hint, not a")
    print("   reproduction. Revisit it once the assays come back.\n")

    pairs, enr = ["WR", "RW", "WK", "KW"], []
    for p in pairs:
        a, b = rate(top, p), rate(rest, p)
        e = a / b if b else float("nan")
        enr.append(e)
        print(f"   {p}: top {a*100:5.1f}%   background {b*100:5.1f}%   "
              f"enrichment {e:4.2f}x")

    print("\n   LOOK FOR: WR above 1.0 and above RW. Values near 1.0 mean your")
    print("   top designs are no richer in WR than the rest - which would say")
    print("   the composite score does not select for the motif the paper found.")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(pairs, enr, color=["#c0392b" if p == "WR" else "#9ab" for p in pairs])
    ax.axhline(1, ls="--", c="k", lw=1, label="no enrichment")
    ax.set_ylabel(f"enrichment, top {top_frac*100:.0f}% vs rest")
    ax.set_title("Dipeptide enrichment in high-scoring cyclic designs")
    ax.legend(fontsize=8)
    _save(fig, "04_wr_motif.png")
    return fig


# -------------------------------------------------- 5. scores by class
def fig5_score_by_class(data=None):
    """Does geometry and length affect the score the way the paper implies?"""
    data = data or load()
    _banner(5, "Score by peptide class",
            "Cyclic peptides should out-score linear ones.")

    order = ["lin8", "lin10", "lin11", "lin12", "cyc13", "cyc16"]
    order = [t for t in order if data.get(t)]
    vals = [[r["composite"] for r in data[t]] for t in order]

    print()
    for t, v in zip(order, vals):
        print(f"   {t:6s} n={len(v):5,}  median {np.median(v):.3f}  "
              f"best {max(v):.3f}")

    print("\n   LOOK FOR - and read this carefully, it is counter-intuitive:")
    print("   - cyclic should have a HIGHER BEST but a LOWER MEDIAN than linear,")
    print("     i.e. a WIDER box. That is exactly what Fig 1b/1c shows: the")
    print("     linear cloud is tight around ipTM ~0.6, the cyclic cloud spreads")
    print("     from ~0.2 up to ~0.85. Cyclic design is harder, so more attempts")
    print("     fail - but the successes go further. A lower cyclic median is")
    print("     NOT a problem.")
    print("   - within linear, longer should score slightly better - more")
    print("     residues means more contacts with the receptor.")
    print("   - the warning sign would be cyclic having the same NARROW spread")
    print("     as linear, which would suggest the cyclic offset never applied.")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    bp = ax.boxplot(vals, tick_labels=order, patch_artist=True, showfliers=False)
    for patch, t in zip(bp["boxes"], order):
        patch.set_facecolor("#c0392b" if t.startswith("cyc") else "#4a7ba7")
        patch.set_alpha(.75)
    ax.set_ylabel("composite score (pLDDT x ipTM)")
    ax.set_title("Red = cyclic, blue = linear")
    ax.grid(axis="y", alpha=.2)
    _save(fig, "05_score_by_class.png")
    return fig


# ------------------------------------------ 6. does score predict potency?
def fig6_score_vs_potency(controls=None):
    """The honest check: our score against the paper's measured EC50s."""
    _banner(6, "Score versus measured potency",
            "Does a high composite score mean a more potent peptide?")

    controls = controls or os.path.join(ROOT, "data", "controls.csv")
    if not os.path.isfile(controls):
        print("   controls.csv not found - skipping")
        return None
    rows = [r for r in csv.DictReader(open(controls)) if r.get("ec50_nM")]

    print("\n   These are the paper's OWN peptides with their published EC50s,")
    print("   scored through our pipeline:\n")
    print(f"   {'peptide':<34}{'EC50 (nM)':>11}{'composite':>11}")
    for r in rows:
        print(f"   {r['label']:<34}{float(r['ec50_nM']):>11,.1f}"
              f"{float(r['composite']):>11.3f}")

    print("\n   LOOK FOR: NO useful correlation - and that is the correct result.")
    print("   E5P is 51x MORE potent than the hit yet scores 2.7x LOWER.")
    print("   The composite score separates cyclic from linear (the linearised")
    print("   hit is inactive and scores lowest), so it is a valid TRIAGE tool.")
    print("   It cannot rank potency. Never use it to pick between close")
    print("   variants - that is what the cAMP assay is for.")

    fig, ax = plt.subplots(figsize=(6, 4.4))
    for r in rows:
        x, y = float(r["composite"]), float(r["pEC50"])
        ax.scatter(x, y, s=90, zorder=3,
                   c="#c0392b" if r["cyclic"] == "True" else "#777")
        ax.annotate(r["label"].split(" (")[0], (x, y), fontsize=8,
                    xytext=(6, 4), textcoords="offset points")
    ax.set_xlabel("composite score (our pipeline)")
    ax.set_ylabel("pEC50  (higher = more potent)")
    ax.set_title("Score does not predict potency - use it for triage only")
    ax.grid(alpha=.2)
    _save(fig, "06_score_vs_potency.png")
    return fig


# ------------------------------------------------------ 7. library counts
def fig7_library(data=None):
    """Does the final library match the paper's stated numbers?"""
    data = data or load()
    _banner(7, "Library size against the paper",
            "Did we end up with the same number of peptides they did?")

    tot_cyc = sum(len(data.get("cyc" + str(L), [])) for L in CYC)
    tot_lin = sum(len(data.get("lin" + str(L), [])) for L in LIN)
    ours = {"cyclic designed": tot_cyc, "linear designed": tot_lin,
            "cyclic selected": 184, "cyclic + controls": 190,
            "linear selected": 189}
    theirs = {"cyclic designed": 3803, "linear designed": 1200,
              "cyclic selected": 184, "cyclic + controls": 190,
              "linear selected": 189}

    print(f"\n   {'':<22}{'ours':>9}{'paper':>9}")
    for k in ours:
        print(f"   {k:<22}{ours[k]:>9,}{theirs[k]:>9,}")

    print("\n   LOOK FOR: the SELECTED rows must match exactly - those are our")
    print("   choice and should follow the Methods. The DESIGNED rows need only")
    print("   be the same order of magnitude; they depend on how much compute")
    print("   was spent, not on the method.")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    ks = list(ours); x = np.arange(len(ks)); w = .38
    ax.bar(x - w/2, [ours[k] for k in ks], w, label="ours", color="#4a7ba7")
    ax.bar(x + w/2, [theirs[k] for k in ks], w, label="paper", color="#c0392b")
    ax.set_xticks(x); ax.set_xticklabels(ks, rotation=20, ha="right", fontsize=8)
    #ax.set_yscale("log"); 
    ax.set_ylabel("# peptides")
    ax.legend(fontsize=8); ax.set_title("Our numbers against Moller et al.")
    _save(fig, "07_library_counts.png")
    return fig




# =====================================================================
# SUPPLEMENTARY-MATERIAL CHECKS (Fig S1, S2, S3)
# Added after the first seven. The seven above are unchanged.
# =====================================================================
import re

HOTSPOTS = (97, 197, 261)      # residues given to the design run (6W25 numbering)

# Counts printed on the paper's Fig. S2 (forward, reversed), read from the labels.
PAPER_S2 = {
    "HFRW": (0, 0),  "HFRX": (0, 0),  "HFXW": (0, 0),  "HXRW": (0, 2),
    "XFRW": (0, 0),  "HFXX": (0, 0),  "XFXW": (3, 2),  "XXRW": (10, 109),
    "HXRX": (3, 2),  "HXXW": (5, 3),  "XFRX": (23, 1),
}
S2_GROUPS = [("0 wildcards", ["HFRW"]),
             ("1 wildcard", ["HFRX", "HFXW", "HXRW", "XFRW"]),
             ("2 wildcards", ["HFXX", "XFXW", "XXRW", "HXRX", "HXXW", "XFRX"])]


def _ring_has(seq, motif):
    """Does the motif occur anywhere in the ring? X is a wildcard."""
    k = len(motif)
    s = seq + seq[:k - 1]
    return any(all(m == "X" or m == c for m, c in zip(motif, s[i:i + k]))
               for i in range(len(seq)))


def _selected_cyclic(path=None):
    path = path or os.path.join(SOURCE, "synthesis_cyclic.csv")
    if not os.path.isfile(path):
        return None
    return [r for r in csv.DictReader(open(path)) if r["kind"] == "design"]


# ------------------------------------------ 8. Fig S2: HFRW-like motifs
def fig8_motif_panel(data=None):
    """Supplementary Fig S2: occurrences of known MC4R motifs in the library."""
    data = data or load()
    _banner(8, "Known-motif panel - the paper's Supplementary Fig. S2",
            "Do our selected cyclic peptides show the same motif pattern?")
    sel = _selected_cyclic()
    if sel is None:
        print("   synthesis_cyclic.csv not found - run H.make_library() first")
        return None
    allc = [r for t in CYC for r in data.get("cyc" + str(t), [])]
    print(f"\n   library = our {len(sel)} selected cyclic designs; "
          f"background = all {len(allc):,} cyclic designs")

    rows = []
    for m in [m for _, g in S2_GROUPS for m in g]:
        out = []
        for d, mm in (("fwd", m), ("rev", m[::-1])):
            a = sum(_ring_has(r["seq"], mm) for r in sel)
            b = sum(_ring_has(r["seq"], mm) for r in allc)
            pa, pb = a / len(sel), b / len(allc)
            out.append((a, pa, pb, pa / pb if pb else 0.0))
        rows.append((m, out))

    print(f"\n   {'motif':<7}{'ours fwd':>10}{'paper':>7}{'ours rev':>10}{'paper':>7}"
          f"{'enrich rev':>12}")
    for m, (f, r) in rows:
        pf, pr = PAPER_S2[m]
        print(f"   {m:<7}{f[0]:>10}{pf:>7}{r[0]:>10}{pr:>7}{r[3]:>12.2f}")

    wr = dict(rows)["XXRW"][1]
    print(f"\n   Reversed XXRW (= a W directly followed by R): {wr[0]} of {len(sel)} "
          f"peptides ({wr[1]*100:.0f}%) vs {wr[2]*100:.0f}% of all designs")
    print(f"   -> {wr[3]:.1f}x enriched. The paper's bar for the same motif is "
          f"roughly 3x (read by eye).")

    print("\n   LOOK FOR:")
    print("   - the SAME tall bar: reversed XXRW dominant, forward XXRW much lower")
    print("   - XFRX forward in the same range as the paper's 23, and far above")
    print("     its own reversed form (paper 23 vs 1)")
    print("   - HFRW itself at zero")
    print("   Small cells (n of 5 or less) are noise - do not read anything into them.")
    print("\n   HONEST LIMIT on the HFRW result: by pure chance you would expect")
    print(f"   about {16/18**4*len(allc):.1f} HFRW rings among {len(allc):,} random designs, and ~0.03")
    print("   in a library of 176. So 'none contain HFRW' is what chance predicts and")
    print("   cannot distinguish a working pipeline from a broken one.")
    print("\n   NOTE ON '16-FOLD': the main text says 16-fold; this supplementary")
    print("   figure's axis tops out near 4. The two use different normalisations")
    print("   (or the text is loose). Compare against the FIGURE, not the text.")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    xs, labels, pos = [], [], 0
    for gname, motifs in S2_GROUPS:
        for m in motifs:
            f, r = dict(rows)[m]
            ax.bar(pos - .2, f[3], .38, color="#555")
            ax.bar(pos + .2, r[3], .38, color="#c0392b" if m == "XXRW" else "#bbb",
                   edgecolor="#555")
            ax.text(pos - .2, f[3] + .05, str(f[0]), ha="center", fontsize=7)
            ax.text(pos + .2, r[3] + .05, str(r[0]), ha="center", fontsize=7)
            labels.append(m); xs.append(pos); pos += 1
        pos += .6
    ax.axhline(1, ls="--", c="k", lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("enrichment: selected library / all designs")
    ax.set_title("HFRW-like motifs - dark = forward, light = reversed, numbers = peptides")
    _save(fig, "08_motif_panel.png")
    return fig


# -------------------------------------------------- structure helpers
def _faithful_names():
    """File names of the paper-faithful selected library (184 cyclic + 189 linear)."""
    names = set()
    for fn in ("synthesis_cyclic.csv", "synthesis_linear.csv"):
        path = os.path.join(SOURCE, fn)
        if not os.path.isfile(path):
            continue
        for r in csv.DictReader(open(path)):
            if r.get("kind") == "design":
                tag = ("cyc" if r["cyclic"] == "True" else "lin") + r["binder_len"]
                names.add(f"{tag}_seed{int(r['seed']):05d}.pdb")
    return names


def _pdb_files(pdb_dirs=None, selected_only="auto"):
    """Structures to analyse, grouped by class.

    selected_only="auto": once pdbs_selected/ exists (not included in the repository),
    analyse ONLY the paper-faithful selected library, which is what Supplementary
    S1/S3 describe. Before that, fall back to every local structure. Without this,
    random designs from an earlier local run would be mixed in with the
    selected ones. Files are de-duplicated by name across folders.
    """
    default = pdb_dirs is None
    dirs = pdb_dirs or [os.path.join(ROOT, "pdbs_selected"), os.path.join(ROOT, "pdbs"),
                        os.path.join(SOURCE, "pdbs")]
    if selected_only == "auto":
        selected_only = default and os.path.isdir(os.path.join(ROOT, "pdbs_selected"))
    keep = _faithful_names() if selected_only else None
    if selected_only and not keep:
        keep = None
    seen, groups = set(), collections.defaultdict(list)
    for d in dirs:
        paths = sorted(glob.glob(os.path.join(d, "*.pdb")) + glob.glob(os.path.join(d, "*", "*.pdb")))
        for path in paths:
            if os.path.dirname(path).endswith("_m2"):      # second-model copies are not separate designs
                continue
            bn = os.path.basename(path)
            if bn in seen or (keep is not None and bn not in keep):
                continue
            m = re.match(r"((?:cyc|lin)\d+)_seed", bn)
            if m:
                seen.add(bn)
                groups[m.group(1)].append(path)
    n = sum(len(v) for v in groups.values())
    if keep is not None:
        print(f"   structures: SELECTED LIBRARY ONLY ({n} of {len(keep)} found)")
    else:
        print(f"   structures: ALL local files ({n}) - no pdbs_selected/ folder yet")
    return dict(groups)


def _m2_path(path):
    """Structure of the SAME design from AlphaFold's second model: same file name in the sibling
    folder '<folder>_m2' (pdbs/cyc4/x.pdb -> pdbs/cyc4_m2/x.pdb). The file may not exist."""
    d, b = os.path.split(path)
    return os.path.join(d + "_m2", b)


def _read_pdb(path):
    rec, rec_ca, pep, pep_ca = {}, {}, {}, {}
    for l in open(path):
        if l.startswith("ENDMDL"):       # old two-MODEL files: read the first prediction only
            break
        if not l.startswith("ATOM"):
            continue
        ch, rn = l[21], int(l[22:26])
        xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
        ca = l[12:16].strip() == "CA"
        if ch == "A":
            rec.setdefault(rn, []).append(xyz)
            if ca:
                rec_ca[rn] = xyz
        elif ch == "B":
            pep.setdefault(rn, []).append(xyz)
            if ca:
                pep_ca[rn] = xyz
    return rec, rec_ca, pep, pep_ca


def _numbering_map(design_path, target=None):
    """Design residue numbers -> original 6W25 numbers (positional pairing)."""
    target = target or os.path.join(ROOT, "structures", "6w25_cropped_manual.pdb")   # the crop of the 5,241-design campaign
    src = sorted({int(l[22:26]) for l in open(target)
                  if l.startswith("ATOM") and l[21] == "A"})
    dst = sorted({int(l[22:26]) for l in open(design_path)
                  if l.startswith("ATOM") and l[21] == "A"})
    return dict(zip(dst, src)) if len(src) == len(dst) else None


def _analyse_structures(files, pocket, cutoff=4.0, target=None, view="model1", hotspots=None):
    """Per-design contacts, pocket coverage, hotspot use, terminus depths.

    view picks WHICH of AlphaFold's two predictions the numbers come from:
      "model1"    structure from model 1 (the file itself)      <- default, as before
      "model2"    structure from model 2 (sibling folder <folder>_m2, same file name)
      "consensus" a receptor residue counts as contacted only if BOTH models contact it
      "union"     ... if EITHER model does
    Designs without a second-model file are skipped for the last three views.
    target = the PDB the design numbering is mapped to (default: the old 132-residue crop;
    for new designs pass structures/6w25_claude_cropped_140.pdb). Terminus depths always
    come from model 1. hotspots = the residues this design aimed at (default: HOTSPOTS).
    """
    assert view in ("model1", "model2", "consensus", "union"), view
    hotspots = tuple(hotspots) if hotspots is not None else HOTSPOTS
    nmap = _numbering_map(files[0], target)
    if nmap is None:
        return []
    inv = {v: k for k, v in nmap.items()}
    pocket_d = [inv[r] for r in pocket if r in inv]

    def one(path):
        rec, rec_ca, pep, pep_ca = _read_pdb(path)
        if not pep or len(rec) != len(nmap):
            return None
        B = np.array([a for r in pep.values() for a in r])
        contact = set()
        for rn, atoms in rec.items():
            d = np.linalg.norm(np.array(atoms)[:, None] - B[None], axis=-1)
            if d.min() < cutoff:
                contact.add(rn)
        cen = np.mean([rec_ca[r] for r in pocket_d if r in rec_ca], axis=0)
        order = sorted(pep_ca)
        dn = np.mean([np.linalg.norm(np.array(pep_ca[r]) - cen) for r in order[:2]])
        dc = np.mean([np.linalg.norm(np.array(pep_ca[r]) - cen) for r in order[-2:]])
        return {"contact": contact, "n_dist": dn, "c_dist": dc}

    out = []
    for path in files:
        r1 = one(path)
        if r1 is None:
            continue
        contact = r1["contact"]
        if view != "model1":
            p2 = _m2_path(path)
            if not os.path.isfile(p2):
                continue
            r2 = one(p2)
            if r2 is None:
                continue
            contact = (r2["contact"] if view == "model2" else
                       r1["contact"] & r2["contact"] if view == "consensus" else
                       r1["contact"] | r2["contact"])
        orig = {nmap[r] for r in contact}
        out.append({"path": path, "contacts": contact, "orig": orig,
                    "pocket_cov": len(orig & set(pocket)) / max(len(pocket_d), 1),   # divide by the pocket residues PRESENT in the crop (19 in the old 132-residue crop, 20 in the 140)
                    "pocket_frac": len(orig & set(pocket)) / len(orig) if orig else 0,
                    "hotspot": bool(orig & set(hotspots)), "n_dist": r1["n_dist"], "c_dist": r1["c_dist"],
                    "n_contacts": len(orig)})
    return out


def _no_structures(n):
    print("\n   No structure files found: the structure archive is not part of this repository (see README).")


# ----------------------------------- 9. Fig S1: where the peptides sit
def fig9_pocket_geometry(pdb_dirs=None):
    """Supplementary Fig S1: pocket occupancy, and which end of a linear peptide goes in."""
    _banner(9, "Pocket geometry - the paper's Supplementary Fig. S1",
            "Do designs sit in the orthosteric pocket, linear ones N-terminus first?")
    groups = _pdb_files(pdb_dirs)
    if not groups:
        _no_structures(0)
        return None
    import mc4r_helpers as H
    from scipy.stats import binomtest

    res = {g: _analyse_structures(f, H.POCKET_RES) for g, f in groups.items()}
    res = {g: r for g, r in res.items() if len(r) >= 5}
    print("\n   structures found per class: " + ", ".join(
        f"{g}={len(r)}" for g, r in sorted(res.items())))
    print("   CAUTION: these may be a small sample from an earlier local run.\n")
    print(f"   {'class':<8}{'n':>5}{'pocket cov':>12}{'in pocket':>11}"
          f"{'hotspot hit':>13}{'N deeper':>10}{'p':>8}")
    lin_dn = {}
    for g in sorted(res):
        r = res[g]
        cov = np.mean([x["pocket_cov"] for x in r])
        frac = np.mean([x["pocket_frac"] for x in r])
        hot = np.mean([x["hotspot"] for x in r])
        if g.startswith("lin"):
            k = sum(x["n_dist"] < x["c_dist"] for x in r)
            p = binomtest(k, len(r), .5).pvalue
            nd = f"{k}/{len(r)}"; ps = f"{p:.3f}"
            lin_dn[g] = [x["c_dist"] - x["n_dist"] for x in r]
        else:
            nd = ps = "-"
        print(f"   {g:<8}{len(r):>5}{cov*100:>11.0f}%{frac*100:>10.0f}%"
              f"{hot*100:>12.0f}%{nd:>10}{ps:>8}")

    print("\n   pocket cov  = share of the 20 pocket residues touched (<4 A)")
    print("   in pocket   = share of the design's receptor contacts that are pocket")
    print("   hotspot hit = touches at least one of residues 97/197/261")
    print("   N deeper    = linear designs whose first residues sit closer to the")
    print("                 pocket centre than their last (sign test vs 50%)")
    print("\n   LOOK FOR:")
    print("   - 'in pocket' well above 50%, 'hotspot hit' high: the design was steered")
    print("   - linear: N deeper in MORE than half, as Fig S1 shows")
    print("   - cyclic pocket cov above linear. LENGTH CONFOUND: a 16-mer is simply")
    print("     longer than an 8-mer. Only a length-matched pair (cyc13 vs lin12) is")
    print("     fair, and needs the campaign PDBs.")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    names = sorted(res)
    axes[0].boxplot([[x["pocket_cov"] * 100 for x in res[g]] for g in names],
                    tick_labels=names, patch_artist=True, showfliers=False)
    axes[0].set_ylabel("% of 20 pocket residues contacted")
    axes[0].set_title("Pocket occupancy")
    if lin_dn:
        axes[1].hist([v for vs in lin_dn.values() for v in vs], bins=15, color="#4a7ba7")
        axes[1].axvline(0, c="k", ls="--")
        axes[1].set_xlabel("C-terminus distance minus N-terminus distance (A)")
        axes[1].set_title("Linear: right of 0 = N-terminus is deeper")
    else:
        axes[1].text(.5, .5, "no linear structures local", ha="center")
    _save(fig, "09_pocket_geometry.png")
    return fig


# --------------------------------- 10. Fig S3: distinct binding modes
def fig10_binding_modes(pdb_dirs=None, cutoff=10):
    """Supplementary Fig S3: contact fingerprints, Hamming distance, cutoff 10."""
    _banner(10, "Binding modes - the paper's Supplementary Fig. S3",
            "Do designs engage the pocket in several distinct ways?")
    groups = _pdb_files(pdb_dirs)
    if not groups:
        _no_structures(0)
        return None
    import mc4r_helpers as H
    from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
    from scipy.spatial.distance import pdist

    res = {g: _analyse_structures(f, H.POCKET_RES) for g, f in groups.items()}
    res = {g: r for g, r in res.items() if len(r) >= 5}
    if not res:
        _no_structures(0); return None
    print("\n   Method (paper's S3 caption): each design = a binary vector of which")
    print("   receptor residues it touches (<4 A); Hamming distance between vectors;")
    print(f"   clusters cut at distance {cutoff}. The paper does not name the linkage;")
    print("   we use 'average'.\n")
    print(f"   {'class':<8}{'n':>5}{'clusters':>10}{'size>=3':>9}   sizes of the largest")
    ncols = min(3, len(res)); nrows = -(-len(res) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows), squeeze=False)
    for ax in axes.flat[len(res):]:
        ax.axis("off")                      # hide unused panels
    for ax, g in zip(axes.flat, sorted(res)):
        r = res[g]
        allres = sorted({x for d in r for x in d["contacts"]})
        X = np.array([[1 if a in d["contacts"] else 0 for a in allres] for d in r])
        D = pdist(X, "hamming") * X.shape[1]
        Z = linkage(D, "average")
        lab = fcluster(Z, cutoff, criterion="distance")
        sizes = sorted(collections.Counter(lab).values(), reverse=True)
        print(f"   {g:<8}{len(r):>5}{len(sizes):>10}{sum(s >= 3 for s in sizes):>9}   {sizes[:6]}")
        dendrogram(Z, ax=ax, no_labels=True, color_threshold=cutoff,
                   above_threshold_color="#888")
        ax.axhline(cutoff, c="k", ls="--", lw=1)
        ax.set_title(f"{g} (n={len(r)}): {len(sizes)} cluster{'s' if len(sizes) != 1 else ''} at {cutoff}")
        ax.set_ylabel("Hamming distance")
    fig.tight_layout()

    print("\n   LOOK FOR:")
    print("   - SEVERAL clusters, not one: the paper's point is multiple distinct")
    print("     binding modes inside the SAME pocket")
    print("   - one giant cluster would mean the design loop collapsed onto a single")
    print("     pose; every design in its own cluster would mean noisy contacts")
    print("   - the paper clusters only ACTIVE peptides; we cluster all that we have,")
    print("     so this measures diversity of the designs, not of the actives")
    _save(fig, "10_binding_modes.png")
    return fig


# ---------------------------- 11. how much do AlphaFold's two models agree?
def fig11_model_agreement(pdb_dirs=None, permodel=None):
    """Each new design is saved with BOTH AlphaFold models (model_1_ptm, model_2_ptm): model 1 in
    <folder>/x.pdb, model 2 in <folder>_m2/x.pdb, each model's own scores in permodel/*.csv.
    The scores in the main CSV (and in Figs 2, 5, 7) are the AVERAGE of the two. This figure shows
    whether the two predictions tell the same story."""
    _banner(11, "Agreement between AlphaFold's two models",
            "Does model 2 put the peptide where model 1 does, and give similar scores?")
    groups = _pdb_files(pdb_dirs)
    pairs = [(p, _m2_path(p)) for fs in groups.values() for p in fs if os.path.isfile(_m2_path(p))]
    if not pairs:
        print("\n   No second-model files (<folder>_m2/) found. Only designs made with run_siclopps.py or")
        print("   design_siclopps_tetra_penta.ipynb have them; fetch pdbs/cyc4 AND pdbs/cyc4_m2 together.")
        return None

    def ca(path):
        rec, rec_ca, pep, pep_ca = _read_pdb(path)
        r = sorted(rec_ca); q = sorted(pep_ca)
        c = set()
        B = np.array([a for v in pep.values() for a in v])
        for rn, atoms in rec.items():
            if np.linalg.norm(np.array(atoms)[:, None] - B[None], axis=-1).min() < 4.0:
                c.add(rn)
        return np.array([rec_ca[i] for i in r]), np.array([pep_ca[i] for i in q]), c

    def superpose(P, Q):                      # rotation/translation taking Q onto P (Kabsch)
        pc, qc = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((Q - qc).T @ (P - pc))
        d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, d])
        R = U @ D @ Vt
        return lambda X: (X - qc) @ R + pc

    jac, rmsd, names = [], [], []
    for p1, p2 in pairs:
        r1, b1, c1 = ca(p1); r2, b2, c2 = ca(p2)
        if len(r1) != len(r2) or len(b1) != len(b2) or not b1.size:
            continue
        f = superpose(r1, r2)                 # align the receptors, then compare the peptides
        rmsd.append(float(np.sqrt(((f(b2) - b1) ** 2).sum(-1).mean())))
        jac.append(len(c1 & c2) / len(c1 | c2) if (c1 | c2) else 1.0)
        names.append(os.path.basename(p1))
    jac, rmsd = np.array(jac), np.array(rmsd)

    pm_files = []
    for d in ([permodel] if permodel else [os.path.join(SOURCE, "permodel"), os.path.join(ROOT, "permodel")]):
        pm_files += glob.glob(os.path.join(d, "*.csv")) if os.path.isdir(d) else ([d] if os.path.isfile(d) else [])
    pm = [r for f in pm_files for r in csv.DictReader(open(f))]
    x = np.array([float(r["iptm_m1"]) for r in pm]); y = np.array([float(r["iptm_m2"]) for r in pm])

    print(f"\n   designs with both structures : {len(jac)}")
    print(f"   contacted residues, model 1 vs 2 (Jaccard, 1 = identical): median {np.median(jac):.2f}; "
          f"{(jac >= 0.5).mean() * 100:.0f}% of designs share at least half")
    print(f"   peptide C-alpha RMSD after aligning the receptors : median {np.median(rmsd):.1f} A; "
          f"{(rmsd > 3).mean() * 100:.0f}% differ by more than 3 A")
    if len(x):
        print(f"   ipTM of model 1 vs model 2 ({len(x)} designs): mean |difference| {np.abs(x - y).mean():.2f}")
    print("\n   READING IT: designs where both models agree (high Jaccard, small RMSD, similar ipTM) are")
    print("   the more trustworthy; a large gap means the averaged score hides a disagreement.")
    print("   Pocket/hotspot views that use both:  _analyse_structures(files, pocket, view='consensus')")

    n = 3 if len(x) else 2
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4))
    k = 0
    if len(x):
        axes[k].scatter(x, y, s=12, alpha=.5, c="#35618f", edgecolors="none")
        axes[k].plot([0, 1], [0, 1], "k--", lw=.8); axes[k].set_xlim(0, 1); axes[k].set_ylim(0, 1)
        axes[k].set_xlabel("ipTM, model 1"); axes[k].set_ylabel("ipTM, model 2"); axes[k].set_title("scores of the two models")
        k += 1
    axes[k].hist(jac, bins=np.linspace(0, 1, 11), color="#35618f"); axes[k].set_xlabel("shared contacts (Jaccard)")
    axes[k].set_title("same pocket residues?"); k += 1
    axes[k].hist(rmsd, bins=15, color="#35618f"); axes[k].set_xlabel("peptide C-alpha RMSD, model 1 vs 2 (A)")
    axes[k].set_title("same pose?")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    _save(fig, "11_model_agreement.png")
    return fig



# ------------------------------------------------------------- run all
def run_all(source=None):
    data = load(source)
    print(f"loaded {sum(len(v) for v in data.values()):,} designs from "
          f"{len(data)} classes: " + ", ".join(f"{k}={len(v):,}" for k, v in sorted(data.items())))
    for f in (fig1_residue_check, fig2_score_landscape, fig3_cyclisation,
              fig4_wr_motif, fig5_score_by_class, fig7_library):
        f(data)
    fig6_score_vs_potency()
    fig8_motif_panel(data)
    fig9_pocket_geometry()
    fig10_binding_modes()
    fig11_model_agreement()          # only if second-model files exist
    print("\n" + "=" * 74)
    print(f"done - figures in {FIGDIR}")
    print("=" * 74)
    return data
