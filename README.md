# AlphaFold-based peptide design method						

I am an experimentalist learning to run and critically check computational analyses. This repository is
what I built while replicating the computational half of

> Møller et al., *De novo designed cyclic MC4R peptide agonist reduces food intake in mice*,
> bioRxiv 2026.05.19.721857

and then asking whether the same approach can design very short (4-residue) cyclic peptides that a
genetically encoded selection system (SICLOPPS, in *E. coli*) could make.

The point of the repository is less the peptides than the checking: every step is compared with what the
paper says, with an explicit verdict, and the places where my first answer was wrong are written down below.

Data

`campaign_5241/designs_<class>.csv`  the 5,241 designs of the campaign: cyc13, cyc16, lin8, lin10, lin11, lin12.
`cyc4_library/designs_cyc4.csv`      the 4-mer designs (scores are the average of AlphaFold models 1 and 2).
`cyc4_library/permodel_cyc4.csv`     pLDDT, ipTM and pTM of each AlphaFold model separately.
`cyc4_library/ranked_unique.csv`     the 56 distinct 4-mer sequences (of 1,000 designs), ranked by composite score.
`controls.csv`                       the paper's reference peptides and their published EC50.

## What you will find here

```
src/
  mc4r_helpers.py        design engine: make_model(), run_batch(), score_sequence(), selection helpers
  run_shard.py           command line: design a batch of one length/geometry (paper settings)
  run_siclopps.py        command line: cyclic 4-7-mers with SICLOPPS rules (residue 1 = Cys/Ser/Thr)
  validate_pipeline.py   the ten checks against the paper -> figures/Møller-like campaign/
  validate_4mers.py      the same checks on the 4-mer library -> figures/cyc4/
  design_moller.ipynb
data/
    designs_cyc4.csv
    designs_cyc5.csv
    designs_cyc6.csv
    designs_cyc13.csv
    designs_cyc16.csv
    designs_lin8.csv
    designs_lin10.csv
    designs_lin11.csv
    designs_lin12.csv
receptor_structures/
    6w25_claude_cropped_140.pdb
    6w25_cropped_manual.pdb
figures/
    cyc4/
    cyc5/
    cyc6/
    Møller-like campaign/
interaction_viewer.html
MC4R_pipeline_validation_report.pdf
```

1. ``src/``: technicalities. ``design_moller.ipynb`` is the original colab notebook coming from [sokrypton&#39;s repository](https://github.com/sokrypton/ColabDesign).
2. ``data/``: Tables with output from each run, subdivided by pepetide length.

   1. Design CSV columns: `seed, binder_len, cyclic, hotspots, seq, plddt, ptm, i_ptm, composite, loss, seconds`.
   2. `hotspots` records the three pocket residues each design was steered towards.
3. ``receptor_structures/``: PDB structures of the receptor. 6w25 = MC4R.
4. ``figures/``: Plots of the data. Examples of the most relevant are shown in the Results section of this document.
5. ``interaction_viewer.html``: 3D-interactive file of best scoring designed peptides inside MC4R binding pocket.
6. ``MC4R_pipeline_validation_report.pdf``: The figures explained in detail.

## Main results

![1797520420049](image/README/1797520420049.png)

![1797520437581](image/README/1797520437581.png)

Scores: `plddt` and `ptm` and `i_ptm` are 0-1; `composite` = plddt x i_ptm; `hotspots` = the three pocket residues the design was steered towards.

The score that AlphaFold gives (pLDDT × ipTM) is useful for triage and does not tell you which peptide
is the better agonist. That is the main caution for anyone using it to pick peptides.

## Status and limits

- **No wet-lab data are in this repository.** A cAMP assay on hMC4R, with the paper's hit as positive control,
  is the experiment that can say whether any peptide works; until then everything here is a computational prediction.
- The pLDDT × ipTM composite is AlphaFold's confidence in its own prediction and is partly optimised by the
  design loop itself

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
