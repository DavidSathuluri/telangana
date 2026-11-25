"""
02_caste_composition_and_mechanisms.py

This script performs two analyses:

1. Caste composition vs caste-blind HVI
2. Within-district caste mechanism gaps relative to OC

Inputs
------
data/final/population_composition_by_district.csv
data/final/seepc_master.csv
results/tables/caste_blind_hvi_reproduced.csv

Outputs
-------
results/tables/caste_composition_hvi_associations.csv
results/tables/scst_hvi_quartiles.csv
results/tables/caste_mechanism_gaps_summary.csv
results/tables/caste_mechanism_gaps_district_level.csv

The analysis does not treat caste identity itself as a vulnerability
indicator. Caste composition is related to an independently constructed
caste-blind HVI.
"""

import numpy as np
import pandas as pd

from scipy.stats import spearmanr, wilcoxon

from statsmodels.stats.multitest import multipletests

from config import (
    SEEPC_MASTER,
    CASTE_COMPOSITION,
    TABLES,
    N_DISTRICTS,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates, description):
    """
    Find the first matching column from candidate names.
    """

    available = {
        col.lower().strip(): col
        for col in df.columns
    }

    for candidate in candidates:

        key = candidate.lower().strip()

        if key in available:
            return available[key]

    raise KeyError(
        f"\nCould not find column for: {description}\n"
        f"Tried: {candidates}\n\n"
        f"Available columns:\n{list(df.columns)}"
    )


def clean_district(series):
    """
    Standardize district names for merging.
    """

    return (
        series
        .astype(str)
        .str.strip()
    )


def paired_wilcoxon(values):
    """
    Wilcoxon signed-rank test against zero.

    Returns statistic and p-value.
    """

    values = pd.Series(values).dropna()

    if len(values) == 0:
        return np.nan, np.nan

    if np.allclose(values, 0):
        return 0.0, 1.0

    result = wilcoxon(
        values,
        alternative="two-sided",
        zero_method="wilcox"
    )

    return (
        result.statistic,
        result.pvalue
    )


# ============================================================
# START
# ============================================================

print("\n" + "=" * 78)
print("02 — CASTE COMPOSITION AND WITHIN-DISTRICT MECHANISM ANALYSIS")
print("=" * 78)


# ============================================================
# LOAD CASTE COMPOSITION
# ============================================================

print("\nLoading caste-composition data...")

composition = pd.read_csv(
    CASTE_COMPOSITION
)

print(
    "Rows:",
    len(composition)
)


if len(composition) != N_DISTRICTS:

    raise ValueError(
        f"Expected {N_DISTRICTS} caste-composition rows, "
        f"found {len(composition)}."
    )


# ============================================================
# LOAD REPRODUCED HVI
# ============================================================

hvi_file = (
    TABLES
    / "caste_blind_hvi_reproduced.csv"
)


if not hvi_file.exists():

    raise FileNotFoundError(
        "\nCould not find reproduced HVI file:\n"
        f"{hvi_file}\n\n"
        "Run 01_build_caste_blind_hvi.py first."
    )


print("\nLoading reproduced caste-blind HVI...")

hvi = pd.read_csv(
    hvi_file
)


# ============================================================
# IDENTIFY COMPOSITION COLUMNS
# ============================================================

composition_district_col = find_column(
    composition,
    [
        "district",
        "district_name",
    ],
    "district"
)


sc_col = find_column(
    composition,
    [
        "sc_share",
        "scheduled_caste_share",
        "sc",
    ],
    "SC share"
)


st_col = find_column(
    composition,
    [
        "st_share",
        "scheduled_tribe_share",
        "st",
    ],
    "ST share"
)


bc_col = find_column(
    composition,
    [
        "bc_share",
        "bc_all_share",
        "backward_class_share",
        "bc",
    ],
    "BC share"
)


oc_col = find_column(
    composition,
    [
        "oc_share",
        "other_caste_share",
        "oc",
    ],
    "OC share"
)


# ============================================================
# CLEAN COMPOSITION
# ============================================================

composition["district"] = clean_district(
    composition[
        composition_district_col
    ]
)


composition = composition.rename(
    columns={
        sc_col:
            "sc_share",

        st_col:
            "st_share",

        bc_col:
            "bc_share",

        oc_col:
            "oc_share",
    }
)


for column in [
    "sc_share",
    "st_share",
    "bc_share",
    "oc_share",
]:

    composition[column] = pd.to_numeric(
        composition[column],
        errors="coerce"
    )


# ============================================================
# CHECK SHARE SCALE
#
# If values are proportions (0-1), convert to percentage points.
# ============================================================

share_columns = [
    "sc_share",
    "st_share",
    "bc_share",
    "oc_share",
]


share_max = (
    composition[
        share_columns
    ]
    .max()
    .max()
)


if share_max <= 1.5:

    print(
        "\nCaste shares appear to be proportions. "
        "Converting to percentage points."
    )

    composition[
        share_columns
    ] = (
        composition[
            share_columns
        ]
        * 100
    )


composition[
    "scst_share"
] = (
    composition[
        "sc_share"
    ]
    +
    composition[
        "st_share"
    ]
)


# ============================================================
# CLEAN HVI DISTRICTS
# ============================================================

hvi["district"] = clean_district(
    hvi["district"]
)


# ============================================================
# MERGE COMPOSITION + HVI
# ============================================================

composition_hvi = composition.merge(
    hvi[
        [
            "district",
            "hvi",
            "hvi_rank",
        ]
    ],
    on="district",
    how="inner",
    validate="one_to_one"
)


print(
    "\nMerged caste composition + HVI districts:",
    len(composition_hvi)
)


if len(composition_hvi) != N_DISTRICTS:

    raise ValueError(
        "Caste composition and HVI did not match all 33 districts."
    )


# ============================================================
# CASTE COMPOSITION ASSOCIATIONS
# ============================================================

print("\n" + "=" * 78)
print("CASTE COMPOSITION VS CASTE-BLIND HVI")
print("=" * 78)


association_rows = []


association_variables = [
    (
        "SC share",
        "sc_share"
    ),
    (
        "ST share",
        "st_share"
    ),
    (
        "BC share",
        "bc_share"
    ),
    (
        "OC share",
        "oc_share"
    ),
    (
        "SC+ST share",
        "scst_share"
    ),
]


for label, column in association_variables:

    rho, pvalue = spearmanr(
        composition_hvi[column],
        composition_hvi["hvi"]
    )

    association_rows.append(
        {
            "caste_measure":
                label,

            "spearman_rho":
                rho,

            "p_value":
                pvalue,

            "n_districts":
                len(composition_hvi),
        }
    )

    print(
        f"{label:<15} "
        f"rho = {rho: .4f}   "
        f"p = {pvalue:.4f}"
    )


association_df = pd.DataFrame(
    association_rows
)


association_file = (
    TABLES
    / "caste_composition_hvi_associations.csv"
)


association_df.to_csv(
    association_file,
    index=False
)


# ============================================================
# SC+ST QUARTILE ANALYSIS
# ============================================================

composition_hvi[
    "scst_quartile"
] = pd.qcut(
    composition_hvi[
        "scst_share"
    ],
    q=4,
    labels=[
        "Q1 lowest",
        "Q2",
        "Q3",
        "Q4 highest",
    ]
)


quartiles = (
    composition_hvi
    .groupby(
        "scst_quartile",
        observed=False
    )
    .agg(
        n_districts=(
            "district",
            "count"
        ),
        mean_scst_share=(
            "scst_share",
            "mean"
        ),
        mean_hvi=(
            "hvi",
            "mean"
        ),
        median_hvi=(
            "hvi",
            "median"
        ),
        min_hvi=(
            "hvi",
            "min"
        ),
        max_hvi=(
            "hvi",
            "max"
        ),
    )
    .reset_index()
)


quartile_file = (
    TABLES
    / "scst_hvi_quartiles.csv"
)


quartiles.to_csv(
    quartile_file,
    index=False
)


print("\nSC+ST quartile summaries:")

print(
    quartiles.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


# ============================================================
# LOAD SEEEPC MASTER
# ============================================================

print("\n" + "=" * 78)
print("WITHIN-DISTRICT CASTE MECHANISM ANALYSIS")
print("=" * 78)


seepc = pd.read_csv(
    SEEPC_MASTER
)


print(
    "\nSEEEPC rows:",
    len(seepc)
)


# ============================================================
# IDENTIFY SEEEPC COLUMNS
# ============================================================

district_col = find_column(
    seepc,
    [
        "district",
        "district_name",
    ],
    "SEEEPC district"
)


social_col = find_column(
    seepc,
    [
        "social_category",
        "social_group",
        "category",
    ],
    "social category"
)


hut_col = find_column(
    seepc,
    [
        "hut_dwelling",
    ],
    "hut dwelling"
)


shell_col = find_column(
    seepc,
    [
        "shell_asbestos",
    ],
    "shell/asbestos housing"
)


agri_col = find_column(
    seepc,
    [
        "agricultural_labour",
        "agricultural_labor",
    ],
    "agricultural labour"
)


construction_col = find_column(
    seepc,
    [
        "construction_worker",
        "construction_work",
    ],
    "construction work"
)


money_lender_col = find_column(
    seepc,
    [
        "money_lender",
        "money_lender_borrowing",
    ],
    "money-lender borrowing"
)


electricity_col = find_column(
    seepc,
    [
        "electricity",
        "electricity_access",
    ],
    "electricity"
)


wet_land_col = find_column(
    seepc,
    [
        "wet_land",
        "wet_land_access",
    ],
    "wet land"
)


tap_col = find_column(
    seepc,
    [
        "tap_within_house",
        "in_house_tap",
    ],
    "tap within house"
)


# ============================================================
# CLEAN SOCIAL CATEGORY
# ============================================================

seepc["district"] = clean_district(
    seepc[
        district_col
    ]
)


seepc["social_category_clean"] = (
    seepc[
        social_col
    ]
    .astype(str)
    .str.strip()
    .str.lower()
)


print(
    "\nSocial categories:",
    sorted(
        seepc[
            "social_category_clean"
        ]
        .unique()
    )
)


# ============================================================
# STANDARDIZE SOCIAL LABELS
# ============================================================

social_mapping = {
    "sc":
        "sc",

    "st":
        "st",

    "bc_all":
        "bc",

    "bc":
        "bc",

    "oc":
        "oc",
}


seepc[
    "group"
] = seepc[
    "social_category_clean"
].map(
    social_mapping
)


mechanism_data = seepc[
    seepc[
        "group"
    ].isin(
        [
            "sc",
            "st",
            "bc",
            "oc",
        ]
    )
].copy()


print(
    "Rows retained for SC/ST/BC/OC:",
    len(mechanism_data)
)


expected_rows = (
    N_DISTRICTS
    * 4
)


if len(mechanism_data) != expected_rows:

    print(
        "\nWarning:"
    )

    print(
        f"Expected approximately {expected_rows} rows "
        f"for four broad groups, found {len(mechanism_data)}."
    )


# ============================================================
# SELECT MECHANISMS
# ============================================================

mechanisms = {
    "agricultural_labour": {
        "column":
            agri_col,

        "protective":
            False,
    },

    "shell_asbestos": {
        "column":
            shell_col,

        "protective":
            False,
    },

    "money_lender": {
        "column":
            money_lender_col,

        "protective":
            False,
    },

    "electricity": {
        "column":
            electricity_col,

        "protective":
            True,
    },

    "wet_land": {
        "column":
            wet_land_col,

        "protective":
            True,
    },

    "hut_dwelling": {
        "column":
            hut_col,

        "protective":
            False,
    },

    "construction_worker": {
        "column":
            construction_col,

        "protective":
            False,
    },

    "tap_within_house": {
        "column":
            tap_col,

        "protective":
            True,
    },
}


# ============================================================
# BUILD DISTRICT-LEVEL GAP TABLE
# ============================================================

gap_rows = []


for mechanism_name, info in mechanisms.items():

    source_col = info[
        "column"
    ]

    protective = info[
        "protective"
    ]


    temp = mechanism_data[
        [
            "district",
            "group",
            source_col,
        ]
    ].copy()


    temp[
        source_col
    ] = pd.to_numeric(
        temp[
            source_col
        ],
        errors="coerce"
    )


    wide = temp.pivot(
        index="district",
        columns="group",
        values=source_col
    )


    required_groups = [
        "sc",
        "st",
        "bc",
        "oc",
    ]


    missing_groups = [
        group
        for group
        in required_groups
        if group not in wide.columns
    ]


    if missing_groups:

        raise ValueError(
            f"\nMissing groups for {mechanism_name}: "
            f"{missing_groups}"
        )


    for group in [
        "sc",
        "st",
        "bc",
    ]:

        if protective:

            # ------------------------------------------------
            # Protective indicator:
            # positive gap means group has LOWER access than OC
            # ------------------------------------------------

            gap = (
                wide[
                    "oc"
                ]
                -
                wide[
                    group
                ]
            )

        else:

            # ------------------------------------------------
            # Risk indicator:
            # positive gap means group has HIGHER risk than OC
            # ------------------------------------------------

            gap = (
                wide[
                    group
                ]
                -
                wide[
                    "oc"
                ]
            )


        for district, value in gap.items():

            gap_rows.append(
                {
                    "district":
                        district,

                    "mechanism":
                        mechanism_name,

                    "group":
                        group.upper(),

                    "gap_vs_oc":
                        value,

                    "protective_indicator":
                        protective,
                }
            )


district_gaps = pd.DataFrame(
    gap_rows
)


district_gap_file = (
    TABLES
    / "caste_mechanism_gaps_district_level.csv"
)


district_gaps.to_csv(
    district_gap_file,
    index=False
)


# ============================================================
# SUMMARIZE MECHANISM GAPS
# ============================================================

summary_rows = []


for mechanism_name in mechanisms:

    for group in [
        "SC",
        "ST",
        "BC",
    ]:

        subset = district_gaps[
            (
                district_gaps[
                    "mechanism"
                ]
                ==
                mechanism_name
            )
            &
            (
                district_gaps[
                    "group"
                ]
                ==
                group
            )
        ].copy()


        values = subset[
            "gap_vs_oc"
        ]


        statistic, pvalue = paired_wilcoxon(
            values
        )


        summary_rows.append(
            {
                "mechanism":
                    mechanism_name,

                "group":
                    group,

                "n_districts":
                    values.notna().sum(),

                "mean_gap_vs_oc":
                    values.mean(),

                "median_gap_vs_oc":
                    values.median(),

                "min_gap_vs_oc":
                    values.min(),

                "max_gap_vs_oc":
                    values.max(),

                "districts_positive_gap":
                    int(
                        (
                            values
                            >
                            0
                        ).sum()
                    ),

                "districts_negative_gap":
                    int(
                        (
                            values
                            <
                            0
                        ).sum()
                    ),

                "wilcoxon_statistic":
                    statistic,

                "p_value":
                    pvalue,
            }
        )


summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# FDR CORRECTION
#
# Correct separately by caste comparison so the eight
# mechanism tests within each comparison form one family.
# ============================================================

summary[
    "p_fdr"
] = np.nan


for group in [
    "SC",
    "ST",
    "BC",
]:

    mask = (
        summary[
            "group"
        ]
        ==
        group
    )


    pvalues = summary.loc[
        mask,
        "p_value"
    ].values


    valid = ~pd.isna(
        pvalues
    )


    adjusted = np.full(
        len(pvalues),
        np.nan
    )


    if valid.sum() > 0:

        adjusted[
            valid
        ] = multipletests(
            pvalues[
                valid
            ],
            method="fdr_bh"
        )[1]


    summary.loc[
        mask,
        "p_fdr"
    ] = adjusted


summary[
    "fdr_significant_0_05"
] = (
    summary[
        "p_fdr"
    ]
    <
    0.05
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_file = (
    TABLES
    / "caste_mechanism_gaps_summary.csv"
)


summary.to_csv(
    summary_file,
    index=False
)


# ============================================================
# PRINT SC AND ST RESULTS
# ============================================================

display_order = [
    "agricultural_labour",
    "shell_asbestos",
    "money_lender",
    "electricity",
    "wet_land",
    "hut_dwelling",
    "construction_worker",
    "tap_within_house",
]


print("\nSC vs OC:")


sc_display = (
    summary[
        summary[
            "group"
        ]
        ==
        "SC"
    ]
    .set_index(
        "mechanism"
    )
    .loc[
        display_order
    ]
    .reset_index()
)


print(
    sc_display[
        [
            "mechanism",
            "mean_gap_vs_oc",
            "districts_positive_gap",
            "p_fdr",
        ]
    ]
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\nST vs OC:")


st_display = (
    summary[
        summary[
            "group"
        ]
        ==
        "ST"
    ]
    .set_index(
        "mechanism"
    )
    .loc[
        display_order
    ]
    .reset_index()
)


print(
    st_display[
        [
            "mechanism",
            "mean_gap_vs_oc",
            "districts_positive_gap",
            "p_fdr",
        ]
    ]
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# PRINT EXPECTED KEY RESULTS FOR REVIEW
# ============================================================

print("\n" + "=" * 78)
print("KEY RESULTS TO CHECK")
print("=" * 78)


def report_gap(group, mechanism):

    row = summary[
        (
            summary[
                "group"
            ]
            ==
            group
        )
        &
        (
            summary[
                "mechanism"
            ]
            ==
            mechanism
        )
    ].iloc[0]

    print(
        f"{group} — {mechanism:<22} "
        f"mean gap = {row['mean_gap_vs_oc']:.2f} pp; "
        f"positive districts = "
        f"{int(row['districts_positive_gap'])}/{int(row['n_districts'])}; "
        f"FDR p = {row['p_fdr']:.6f}"
    )


for mechanism in display_order:

    report_gap(
        "SC",
        mechanism
    )


print()


for mechanism in display_order:

    report_gap(
        "ST",
        mechanism
    )


# ============================================================
# FILES CREATED
# ============================================================

print("\n" + "=" * 78)
print("FILES CREATED")
print("=" * 78)


print(
    association_file
)

print(
    quartile_file
)

print(
    district_gap_file
)

print(
    summary_file
)


print(
    "\n02_caste_composition_and_mechanisms.py "
    "completed successfully."
)