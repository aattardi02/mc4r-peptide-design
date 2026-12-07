# Data

`campaign_5241/designs_<class>.csv`  the 5,241 designs of the campaign: cyc13, cyc16, lin8, lin10, lin11, lin12.
`cyc4_library/designs_cyc4.csv`      the 4-mer designs (scores are the average of AlphaFold models 1 and 2).
`cyc4_library/permodel_cyc4.csv`     pLDDT, ipTM and pTM of each AlphaFold model separately.
`cyc4_library/ranked_unique.csv`     the 43 distinct 4-mer sequences, ranked by composite score.
`controls.csv`                       the paper's reference peptides and their published EC50.

Scores: `plddt` and `ptm` and `i_ptm` are 0-1; `composite` = plddt x i_ptm; `hotspots` = the three pocket residues the design was steered towards.
