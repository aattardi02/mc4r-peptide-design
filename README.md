# Reproducing and auditing an AlphaFold-based peptide design method (MC4R)

I am an experimentalist learning to run and critically check computational analyses. This repository is
what I built while replicating the computational half of

> Møller et al., *De novo designed cyclic MC4R peptide agonist reduces food intake in mice*,
> bioRxiv 2026.05.19.721857

and then asking whether the same approach can design very short (4-residue) cyclic peptides that a
genetically encoded selection system (SICLOPPS, in *E. coli*) could make.

The point of the repository is less the peptides than the checking: every step is compared with what the
paper says, with an explicit verdict, and the places where my first answer was wrong are written down below.

## What was done

1. **Replicated the design campaign.** AlphaFold2 "hallucination" (ColabDesign v1.1.1 with AfCycDesign
   head-to-tail cyclisation) against the hMC4R orthosteric pocket (PDB 6W25), with the paper's settings.
   5,241 designs: cyclic 13- and 16-mers, linear 8-, 10-, 11- and 12-mers.
2. **Validated the pipeline against the paper, figure by figure** (`src/validate_pipeline.py`,
   `report/`). Each check states its question, the paper's reference, a verdict, and what it does *not* prove.
3. **Extended it to cyclic 4-mers** with SICLOPPS sequence rules (`src/run_siclopps.py`,
   `src/validate_4mers.py`) and ran the same checks on them.

## Main results

| Check                                                                 | Result                                                                                                              |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Method followed: Cys and Met excluded                                 | 0 Cys and 0 Met in 70,657 residues                                                                                  |
| Method followed: library size                                         | 184 cyclic + 6 controls + 189 linear peptides selected, as in the paper                                             |
| Method followed: alanine needed for the paper's cyclisation chemistry | 65% of 13-mers and 87% of 16-mers contain one                                                                       |
| Does my score rank the paper's own peptides?                          | The paper's hit scores higher than 99% of my 3,986 cyclic designs                                                   |
| Does the score predict potency?                                       | **No.** The paper's best variant (E5P) is 51× more potent than the hit but scores 2.7× lower (figure below) |
| Known motif reproduced                                                | A Trp followed by Arg (reversed XXRW) in 43% of the selected cyclic peptides against 18% of all designs, 2.4×      |
| Linear peptides enter the pocket N-terminus first, as in the paper    | 188 of 189                                                                                                          |

![Composite score against measured potency for the paper's own peptides](figures/campaign/02_score_landscape.png)

The score that AlphaFold gives (pLDDT × ipTM) is useful for triage and does not tell you which peptide
is the better agonist. That is the main caution for anyone using it to pick peptides.

## Where checking changed my conclusions

- **"5 models" is really 2.** ColabDesign's binder protocol switches templates on, which restricts it to
  AlphaFold models 1 and 2, so `num_models=5` silently runs two. Scores are averages over those two.
  Every saved structure also contained both models; my first structure analysis merged them into one
  overlaid structure. Fixed: structures are read from model 1, and the 4-mer pipeline writes model 2 to a
  separate file.
- **The receptor crop.** The paper says only "157 residues, intracellular part disregarded". My first hand-made crop
  lacked one of the 20 pocket residues, and one figure divided by 20 although only 19 were present.
  The current crop (`structures/6w25_claude_cropped_140.pdb`, 140 residues) contains all 20; the divisor is now
  the number of pocket residues actually present.
- **Absence of evidence.** The paper's HFRW-like motifs are absent from my selected library, which looks like a
  failure. It is not: a motif with four fixed residues is expected about 0.03 times by chance in a library of 176
  peptides, so a zero carries no information.
- **"16-fold" versus the supplement.** The main text reports a 16-fold enrichment while the supplementary axis tops
  out near 4. I report both and do not claim to have resolved the difference.

## The 4-mer extension

- 544 of 1,000 planned designs finished (20 jobs reached the wall-time limit).
- They contain only **43 distinct sequences** (8%); three of them account for 220 of the 544 designs.
- Composite score median 0.26 against 0.41 for the 13/16-mers. The two are not directly comparable: pLDDT is
  averaged over four residues.
- Trp appears in 17 of 544 designs, so the paper's Trp-Arg motif cannot be tested.
- The random choice of 3 of the 7 hotspot residues did not steer the designs: they touched 1.51 of their chosen 3 hotspots,
  against 1.49 for a random 3-of-7 subset of the same designs.

So with this score the design loop converges on a few solutions at this length. For a diverse set of 4-mers a
different sampling strategy, or longer rings, would be needed.

## Status and limits

- **No wet-lab data are in this repository.** A cAMP assay on hMC4R, with the paper's hit as positive control,
  is the experiment that can say whether any peptide works; until then everything here is a computational prediction.
- The pLDDT × ipTM composite is AlphaFold's confidence in its own prediction and is partly optimised by the
  design loop itself.
- The validation report in `report/` is a snapshot from 25 October 2026. The figures in `figures/` and the
  code are newer; the structure-based Figure 9 numbers changed after the two fixes above.
- Figures 7–10 additionally need the list of selected peptides and the 373 selected structures, which are not
  included (see below).

## Layout

```
src/
  mc4r_helpers.py        design engine: make_model(), run_batch(), score_sequence(), selection helpers
  run_shard.py           command line: design a batch of one length/geometry (paper settings)
  run_siclopps.py        command line: cyclic 4-7-mers with SICLOPPS rules (residue 1 = Cys/Ser/Thr)
  validate_pipeline.py   the ten checks against the paper -> figures/campaign/
  validate_4mers.py      the same checks on the 4-mer library -> figures/cyc4/
data/
  campaign_5241/         every design of the campaign (one CSV per class)
  cyc4_library/          the 4-mer designs, per-model scores, and a summary
  controls.csv           the paper's reference peptides with their published EC50
structures/              receptor crops of PDB 6W25: 140 residues (current) and 132 (used for the 5,241 designs)
figures/                 campaign/ and cyc4/ (png) and summary_4mer.txt
report/                  validation report (PDF), figure by figure
```

Design CSV columns: `seed, binder_len, cyclic, hotspots, seq, plddt, ptm, i_ptm, composite, loss, seconds`.
`hotspots` records the three pocket residues each design was steered towards.

## Reproduce

```bash
pip install -r requirements.txt
pip install git+https://github.com/sokrypton/ColabDesign.git@v1.1.1
mkdir params && curl -fsSL https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar | tar x -C params

# figures from the included data (CPU, about a minute); figures 7-10 are skipped without the extra files
cd src && python -c "import validate_pipeline as V; V.run_all()" && python validate_4mers.py && cd ..

# new designs (needs a GPU)
python src/run_shard.py --len 16 --n 5          # cyclic 16-mers  -> designs_cyc16.csv, pdbs/
python src/run_siclopps.py --len 4 --n 5 --seed-start 0
```

Developed and tested with Python 3.14, JAX 0.11.2 and ColabDesign 1.1.1 on one RTX 3090 Ti; the campaign itself ran on
V100 GPU nodes. ColabDesign 1.1.1 predates these library versions, so `run_shard.py` and `run_siclopps.py` contain the
small compatibility patch it needs (`jnp.clip`).

Note: without the structure files, `validate_4mers.py` rewrites `figures/cyc4/summary_4mer.txt` in a shorter form
(the committed one includes the structure analyses).

Settings: `run_shard.py` and `run_siclopps.py` use the 140-residue crop and draw 3 of the 7 hotspot residues
(97, 129, 197, 258, 261, 284, 288) at random for each run. The 5,241-design campaign used the 132-residue crop and the
fixed hotspots 97, 197, 261 (`mc4r_helpers.LEGACY_TARGET_PDB` and `LEGACY_HOTSPOTS`).

## Credits and how this was made

Built on AlphaFold2 (DeepMind), ColabDesign (Ovchinnikov, Sokrypton and colleagues) and the AfCycDesign
cyclic offset (Rettie et al.). The receptor structure is PDB 6W25. The peptides and EC50 values in
`data/controls.csv` are taken from Møller et al.

The code and analyses were developed together with an AI coding assistant (Claude Code, Anthropic). The
questions, the wet-lab context and the decisions are mine, and the section "Where checking changed my
conclusions" lists corrections made along the way.
