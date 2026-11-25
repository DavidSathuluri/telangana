# Telangana Caste-Disaggregated Social Vulnerability Dataset (TCD-SVD)

**Version:** 1.0  
**Compiler/Creator:** David Sathuluri  
**Status:** Private research dataset associated with a manuscript in preparation.

## Description

The Telangana Caste-Disaggregated Social Vulnerability Dataset (TCD-SVD) is a harmonized district-by-social-category research dataset developed for the analysis of caste-differentiated climate vulnerability in Telangana, India.

The dataset integrates selected social, demographic, housing, infrastructure, occupational, land and financial indicators derived from publicly released Telangana Socio Economic, Education, Employment, Political and Caste Survey (SEEEPC) tables.

The underlying observations originate from official Telangana Government SEEEPC publications. The extraction, cleaning, standardization, harmonization, integration and restructuring of these observations into a common district-by-social-category analytical dataset were undertaken by David Sathuluri for climate-vulnerability research.

## Main dataset

The principal analytical file is:

`data/final/seepc_master.csv`

This file contains 330 district-by-social-category observations representing 33 Telangana study units across 10 social-category rows:

- Total
- Scheduled Castes (SC)
- Scheduled Tribes (ST)
- Backward Classes — all (BC-all)
- BC-A
- BC-B
- BC-C
- BC-D
- BC-E
- Other Castes (OC)

The dataset contains 18 harmonized variables covering:

- household water access;
- electricity access;
- sanitation;
- housing conditions;
- age-related sensitivity;
- disability;
- female-headed households;
- agricultural labour;
- construction work;
- land ownership and wet-land access;
- borrowing from money lenders.

## Research purpose

The dataset was created to support caste-conscious climate-vulnerability analysis.

Its structure allows comparison of heat-relevant social and material conditions both across districts and between social groups within the same district.

The dataset itself does not assign causal effects to caste. Rather, it provides a harmonized empirical structure for examining how caste-differentiated social and material conditions intersect with environmental exposure.

## Dataset compilation and authorship

**Dataset compilation and authorship:** David Sathuluri created and compiled this harmonized research dataset by extracting, cleaning, standardizing, integrating and restructuring publicly released Telangana SEEEPC tables into a district-by-social-category analytical format for climate-vulnerability research.

The underlying source observations remain attributable to the Telangana Government and the original SEEEPC publications.

The term “creator/compiler” refers to the harmonized research dataset and analytical structure, not ownership of the underlying government observations.

## Novelty

To our knowledge, no existing publicly documented dataset integrates district-level SEEEPC social-category data across multiple heat-relevant dimensions—including housing, infrastructure, occupation, demographic sensitivity, land and financial conditions—in a single harmonized structure designed for climate-vulnerability analysis across Telangana.

This statement refers specifically to the integrated research compilation and analytical structure developed for this project.

## Dataset structure

The current master dataset contains the following fields:

- `district`
- `social_category`
- `public_tap`
- `electricity`
- `toilet`
- `hut_dwelling`
- `shell_asbestos`
- `pucca_rcc`
- `age65`
- `disabled_male`
- `disabled_female`
- `female_headed`
- `agricultural_labour`
- `construction_worker`
- `land_ownership`
- `wet_land`
- `money_lender`
- `tap_within_house`

A separate data dictionary documents variable definitions, units, transformations and source provenance.

See:

`data/documentation/DATA_DICTIONARY.csv`

## Relationship to the Heat Vulnerability Index

The dataset provides the social and material indicators used in the caste-blind and caste-specific heat-vulnerability analyses.

The primary Heat Vulnerability Index does not include caste composition as an input. Instead, caste composition and caste-specific conditions are examined after construction of the primary index.

This design helps distinguish environmental heat exposure from caste-differentiated social and material vulnerability.

## Versioning

Version 1.0 represents the harmonized analytical dataset used for the current manuscript.

Future corrections, additions or restructuring should be released as new versions rather than silently replacing Version 1.0.

Recommended versioning:

- Version 1.0 — current manuscript dataset
- Version 1.1 — minor corrections or documentation updates
- Version 2.0 — substantial changes in variables, geographic structure or methodology

## Access

This dataset is currently maintained in a private research repository and is not publicly distributed.

Private status does not alter the authorship and provenance of the harmonized research compilation.

Any future public release, controlled sharing or archival deposit should respect the licensing, attribution and reuse conditions associated with the original SEEEPC source materials.

## Reproducibility

The repository contains the scripts used to reproduce the analytical outputs derived from this dataset.

The main analysis pipeline is:

`scripts/run_all.py`

The repository reproduces the manuscript analyses from the included analysis-ready district-level files. Large raw climate and air-pollution files used during preprocessing are not included in the lightweight repository.

## Citation

Until a formal DOI or data publication is created, the dataset may be cited as:

Sathuluri, D. (2026). *Telangana Caste-Disaggregated Social Vulnerability Dataset (TCD-SVD), Version 1.0*. Unpublished research dataset.

## Provenance note

The social indicators contained in this dataset are derived from publicly released Telangana Government SEEEPC tables.

The research contribution of TCD-SVD lies in the extraction, cleaning, harmonization, integration, documentation and restructuring of those source tables into a consistent district-by-social-category dataset designed for climate-vulnerability analysis.
