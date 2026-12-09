<!-- corrected-heat-release -->
> **Updated corrected heat–caste results (9 December 2026):** [Open the corrected analysis and all 18 figures](replication/corrected_heat_2026-12-09_20261209_101344_565134/README.md). The original files below are retained for historical reproducibility; use the new snapshot for the corrected heat-only analysis. The socioeconomic dataset is unchanged. Legacy joint heat–PM2.5 results have not been rerun.

# Caste Structures Heat Vulnerability Across Telangana, India

This repository contains the reproducible analysis pipeline for a study of caste-differentiated heat vulnerability across 33 Telangana SEEEPC study units.

> **Repository status:** This is a working reproducibility repository associated with a manuscript in preparation. File names, figure numbering and manuscript text may change during co-author review and journal submission.

## Overview

The analysis asks how caste structures the geography and mechanisms of extreme-heat vulnerability in Telangana.

The primary Heat Vulnerability Index (HVI) is deliberately **caste-blind**: caste composition is not used to construct the index. Instead, the analysis proceeds in stages:

1. construct a caste-blind district HVI;
2. test its association with district caste composition;
3. examine within-district caste differences in heat-relevant social and material conditions;
4. construct caste-specific HVI scores under common district heat exposure;
5. evaluate robustness, compositional sensitivity and spatial dependence;
6. conduct an exploratory supplementary analysis of joint heat–PM2.5 exposure.

The repository is organized around one reproducible script per analytical stage.

## Repository structure

```text
telangana/
├── README.md
├── requirements.txt
├── CITATION.cff
├── LICENSE
├── .gitignore
├── boundaries/
│   └── seepc_33_units.geojson
├── data/
│   ├── final/
│   │   ├── seepc_master.csv
│   │   ├── population_composition_by_district.csv
│   │   ├── district_heat_metrics_2001_2024.csv
│   │   ├── caste_blind_hvi.csv
│   │   ├── caste_specific_hvi.csv
│   │   ├── district_pm25_2019_2024.csv
│   │   ├── joint_heat_pm25_2019_2024.csv
│   │   ├── airnow_crea_point_validation_yearly_2019_2024.csv
│   │   └── airnow_crea_point_validation_summary_2019_2024.csv
│   └── external/
│       └── README.md
├── scripts/
│   ├── config.py
│   ├── 01_build_caste_blind_hvi.py
│   ├── 02_caste_composition_and_mechanisms.py
│   ├── 03_build_caste_specific_hvi.py
│   ├── 04_robustness_checks.py
│   ├── 05_spatial_analysis.py
│   ├── 06_pm25_joint_exposure.py
│   ├── 07_airnow_validation.py
│   ├── 08_make_figures.py
│   └── run_all.py
├── results/
│   ├── tables/
│   └── robustness/
├── figures/
└── manuscript/
```

## Main analytical design

### 1. Caste-blind HVI

The primary HVI is constructed from four equally weighted domains:

- **Heat exposure:** mean annual March–June days above 40 °C.
- **Sensitivity:** population aged 65+ and a disability sub-index.
- **Material and occupational vulnerability:** hut dwelling, shell/asbestos housing, agricultural labour, construction work and money-lender borrowing.
- **Adaptive-capacity deficit:** deficits in in-house tap access, electricity access and wet-land access.

Indicators are standardized, oriented so that higher values indicate greater vulnerability, averaged within domains, and the four domain scores are averaged with equal weights. The final HVI is rescaled from 0 to 100.

Caste composition is not included in the primary HVI.

### 2. Caste composition and mechanisms

The caste-blind HVI is compared with district shares of Scheduled Castes (SC), Scheduled Tribes (ST), Backward Classes (BC) and Other Castes (OC).

The analysis also estimates within-district differences between SC, ST and BC groups relative to OC across heat-relevant housing, occupation, infrastructure and financial indicators.

### 3. Caste-specific HVI

Caste-specific HVI scores are calculated for SC, ST, BC and OC populations while holding district heat exposure constant across social groups within the same district.

This design isolates social and material differences within districts without assigning different heat exposure to caste groups that share the same district-level climate field.

### 4. Robustness and spatial analysis

The repository includes:

- independent reproduction of the primary HVI;
- alternative HVI specifications;
- leave-one-indicator-out checks;
- leave-one-district-out caste-composition checks;
- alternative normalization;
- compositional log-ratio sensitivity tests;
- caste-specific HVI sensitivity tests;
- Moran's I;
- OLS, spatial-lag and spatial-error models.

Spatial models are interpreted as tests of spatial structure and association, not as causal estimates of caste effects.

### 5. Supplementary PM2.5 analysis

The supplementary analysis combines March–June heat exposure with district PM2.5 estimates for 2019–2024.

The resulting joint score is an **environmental exposure metric**, not a vulnerability index.

Large raw gridded PM2.5 files are not redistributed in this lightweight repository. See `data/external/README.md`.

## Reproducing the analysis

This repository reproduces the manuscript analyses and figures from the included analysis-ready district-level datasets.

Large raw climate and air-pollution files used during preprocessing are not redistributed here; their role and provenance are documented in `data/external/README.md`.

From the repository root, run:

```powershell
python .\scripts\run_all.py
```

The pipeline executes all eight analytical stages in sequence and stops if any stage fails.

Individual scripts can also be run separately. For example:

```powershell
python .\scripts\01_build_caste_blind_hvi.py
python .\scripts\05_spatial_analysis.py
```

The workflow was developed and tested on Windows using Python 3.14. Required Python packages are listed in `requirements.txt`.

## Expected key checks

A successful run should reproduce, to rounding:

- maximum difference from archived caste-blind HVI: approximately 0.0005;
- caste-blind HVI rank correlation with archived result: 1.000;
- Spearman association between SC+ST share and caste-blind HVI: approximately 0.41;
- caste-specific mean HVI: SC > ST > BC > OC;
- strong positive spatial autocorrelation in the primary HVI;
- attenuation of the district SC+ST association after spatial dependence is modeled.

Exact numerical results are written to `results/tables/` and `results/robustness/`.

## Figures

The pipeline generates:

- **Figure 1** — caste-blind HVI;
- **Figure 2** — caste-blind HVI and SC+ST population share;
- **Figure 3** — within-district caste gaps in heat-relevant mechanisms;
- **Figure 4** — caste-specific HVI;
- **Figure S1** — PM2.5 and joint heat–PM2.5 exposure;
- **Figure S2** — AirNow–CREA consistency assessment;
- **Figure S3** — joint environmental exposure and caste composition.

PNG and PDF versions are written to `figures/`.

## Data notes

The social data are derived from the Telangana Socio Economic, Education, Employment, Political and Caste Survey (SEEEPC) district tables used in the study.

The repository contains the analysis-ready district-level files required to reproduce the reported statistical analyses and figures.

Large external raw climate and PM2.5 files are excluded from Git because of file size and redistribution considerations. Their role in the workflow is documented in `data/external/README.md`.

## Reproducibility scope

This repository is designed to reproduce the manuscript from included analysis-ready district-level inputs.

It does not currently constitute a complete raw-download-to-final-analysis workflow for every external climate and air-pollution product.

This distinction is intentional and should be retained in manuscript data and code availability statements.

## Interpretation

This is an observational ecological and within-district comparative analysis.

District-level associations should not be interpreted as individual-level effects or causal estimates. The strongest evidence in the study comes from the convergence of:

- independently constructed caste-blind vulnerability patterns;
- within-district caste differences in heat-relevant conditions;
- caste-specific vulnerability scores under common heat exposure;
- sensitivity and spatial-dependence analyses.

## Citation

Citation metadata are provided in `CITATION.cff`.

Before public release, update the repository URL and manuscript citation details in `CITATION.cff`.

## License

Code in this repository is released under the MIT License unless otherwise noted.

Data remain subject to the terms, licensing conditions and attribution requirements of their original sources.
