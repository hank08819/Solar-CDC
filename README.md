# Solar-CDC — data and results

This release contains the dataset and every result reported in the paper, with
a script that rebuilds each table from those results. The implementation of the
method is not included here; it is available from the corresponding author on
reasonable request.

## Layout

    data/clean.csv        30,607 Solar Orbiter observations, 2022-01 to 2023-04
    results/              the numbers behind every table in the paper
    make_tables.py        rebuilds the tables from results/, no GPU needed

## Data

`clean.csv` has nine columns. Seven are the model input:

    O7_O6_ratio  C6_C4_ratio  C6_C5_ratio  Fe_O_ratio
    O_ave_charge  velocity  density

`fractional_year` and `label` are present in the file but are not model input.
`label` is an archived classification from earlier work, used in this study
only as an evaluation reference. Five records whose composition ratios are
exactly zero are fill values rather than measurements and are dropped, leaving
the 30,602 observations the paper reports. The underlying Level-2 and Level-3
products are public through NASA CDAWeb (SWA-PAS, SWA-HIS, MAG).

## Results files

    faithful_phys.csv        grid over 6 head counts x 5 latent dimensions,
                             seven observables
    faithful_all.csv         the same grid with the observation time and the
                             archived label appended to the input
    faithful_ksweep10.csv    k in {2,3,4,5}, ten seeds each
    faithful_baselines.csv   PCA, t-SNE and UMAP, each with three clusterers,
                             silhouette inside each method's own 2-D embedding
    external_check.csv       agreement with the published O7+/O6+ taxonomy,
                             including the control trained without O7+/O6+
    top_config_scan.csv      cluster composition across configurations and
                             seeds, with the flag for a cluster in 0.145-0.20
    final_boundary_stats.csv per-cluster plasma properties, boundary-type run
    final_ejecta_stats.csv   per-cluster plasma properties, ejecta-type run

## Rebuilding the tables

    python make_tables.py                 all of them
    python make_tables.py grid ksweep     selected ones

Available: `grid`, `ksweep`, `baselines`, `external`, `clusters`, `scan`.
The script recomputes the reported statistics (Wilcoxon, Friedman,
Kruskal-Wallis, Welch, Mann-Whitney, Cliff's delta) from the CSV files, so the
significance claims in the paper can be checked independently of the
implementation.

## Requirements

    python 3, pandas, scipy
