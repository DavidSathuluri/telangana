"""
01_build_caste_blind_hvi.py

Reconstruct the primary caste-blind Heat Vulnerability Index (HVI)
for the 33 Telangana SEEEPC study units.

Inputs
------
data/final/seepc_master.csv
data/final/district_heat_metrics_2001_2024.csv

Outputs
-------
results/tables/caste_blind_hvi_reproduced.csv
results/tables/caste_blind_hvi_domains.csv
results/tables/caste_blind_hvi_reproduction_check.csv

The primary HVI deliberately excludes caste composition.
"""

from pathlib import Path

import pandas as pd

from config import (
    SEEPC_MASTER,
    HEAT_METRICS,
    TABLES,
    N_DISTRICTS,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates, description):
    """
    Find the first matching column from a list of candidate names.
    Matching is case-insensitive.
    """

    existing = {
        col.lower().strip(): col
        for col in df.columns
    }

    for candidate in candidates:
        key = candidate.lower().strip()

        if key in existing:
            return existing[key]

    raise KeyError(
        f"\nCould not find column for: {description}\n"
        f"Tried: {candidates}\n\n"
        f"Available columns:\n{list(df.columns)}"
    )


def zscore(series):
    """
    Standardize using the sample standard deviation.
    """

    series = pd.to_numeric(
        series,
        errors="coerce"
    )

    mean_value = series.mean()

    sd_value = series.std(
        ddof=1
    )

    if pd.isna(sd_value) or sd_value == 0:
        raise ValueError(
            "Cannot standardize variable because standard deviation is zero or missing."
        )

    return (
        series - mean_value
    ) / sd_value


def rescale_0_100(series):
    """
    Rescale values to the 0-100 range.
    """

    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:
        raise ValueError(
            "Cannot rescale a constant series."
        )

    return (
        (series - minimum)
        /
        (maximum - minimum)
        * 100
    )


# ============================================================
# START
# ============================================================

print("\n" + "=" * 72)
print("01 — BUILD CASTE-BLIND HEAT VULNERABILITY INDEX")
print("=" * 72)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading SEEEPC master dataset...")

seepc = pd.read_csv(
    SEEPC_MASTER
)

print(
    "Rows:",
    len(seepc)
)

print(
    "Columns:",
    len(seepc.columns)
)


print("\nLoading district heat metrics...")

heat = pd.read_csv(
    HEAT_METRICS
)

print(
    "Rows:",
    len(heat)
)


# ============================================================
# FIND CORE COLUMNS
# ============================================================

district_col = find_column(
    seepc,
    [
        "district",
        "district_name",
    ],
    "district"
)


social_col = find_column(
    seepc,
    [
        "social_category",
        "social_group",
        "category",
        "caste_category",
    ],
    "social category"
)


heat_district_col = find_column(
    heat,
    [
        "district",
        "district_name",
    ],
    "heat district"
)


heat_exposure_col = find_column(
    heat,
    [
        "mean_days_above_40c_per_year",
        "mean_annual_days_above_40c",
        "days_above_40c_per_year",
        "days_above_40c",
    ],
    "mean annual days above 40 C"
)


# ============================================================
# FIND SOCIAL INDICATOR COLUMNS
# ============================================================

age65_col = find_column(
    seepc,
    [
        "age65",
        "age_65_plus",
        "aged_65_plus",
        "population_65_plus",
        "population_age_65_plus",
    ],
    "population aged 65+"
)


male_disability_col = find_column(
    seepc,
    [
        "male_disability",
        "disability_male",
        "male_disabled",
        "disabled_male",
    ],
    "male disability"
)


female_disability_col = find_column(
    seepc,
    [
        "female_disability",
        "disability_female",
        "female_disabled",
        "disabled_female",
    ],
    "female disability"
)


hut_col = find_column(
    seepc,
    [
        "hut_dwelling",
        "hut",
        "hut_house",
    ],
    "hut dwelling"
)


shell_col = find_column(
    seepc,
    [
        "shell_asbestos",
        "shell_asbestos_dwelling",
        "asbestos",
        "shell_or_asbestos",
    ],
    "shell/asbestos housing"
)


agri_col = find_column(
    seepc,
    [
        "agricultural_labour",
        "agricultural_labor",
        "agri_labour",
        "agri_labor",
    ],
    "agricultural labour"
)


construction_col = find_column(
    seepc,
    [
        "construction_worker",
        "construction_work",
        "construction_labour",
        "construction_labor",
    ],
    "construction work"
)


money_lender_col = find_column(
    seepc,
    [
        "money_lender",
        "money_lender_borrowing",
        "borrow_money_lender",
        "borrowing_money_lender",
    ],
    "money-lender borrowing"
)


tap_col = find_column(
    seepc,
    [
        "tap_within_house",
        "in_house_tap",
        "tap_in_house",
        "tap_within_home",
    ],
    "in-house tap access"
)


electricity_col = find_column(
    seepc,
    [
        "electricity",
        "electricity_access",
    ],
    "electricity access"
)


wet_land_col = find_column(
    seepc,
    [
        "wet_land",
        "wetland",
        "wet_land_access",
    ],
    "wet-land access"
)


# ============================================================
# PRINT DETECTED COLUMNS
# ============================================================

print("\nDetected columns:")

print(
    "district                 ->",
    district_col
)

print(
    "social_category          ->",
    social_col
)

print(
    "age65                    ->",
    age65_col
)

print(
    "male disability          ->",
    male_disability_col
)

print(
    "female disability        ->",
    female_disability_col
)

print(
    "hut dwelling             ->",
    hut_col
)

print(
    "shell/asbestos           ->",
    shell_col
)

print(
    "agricultural labour      ->",
    agri_col
)

print(
    "construction worker      ->",
    construction_col
)

print(
    "money lender             ->",
    money_lender_col
)

print(
    "tap within house         ->",
    tap_col
)

print(
    "electricity              ->",
    electricity_col
)

print(
    "wet land                 ->",
    wet_land_col
)

print(
    "heat exposure            ->",
    heat_exposure_col
)


# ============================================================
# STANDARDIZE SOCIAL CATEGORY LABELS
# ============================================================

seepc[social_col] = (
    seepc[social_col]
    .astype(str)
    .str.strip()
    .str.lower()
)


print(
    "\nSocial categories found:",
    sorted(
        seepc[
            social_col
        ].dropna().unique()
    )
)


# ============================================================
# KEEP TOTAL ROWS
# ============================================================

total_labels = {
    "total",
    "all",
    "overall",
    "all_categories",
    "all category",
}


total = seepc[
    seepc[
        social_col
    ].isin(
        total_labels
    )
].copy()


print(
    "\nTotal-population rows:",
    len(total)
)


if len(total) != N_DISTRICTS:

    raise ValueError(
        f"\nExpected {N_DISTRICTS} total-population rows, "
        f"but found {len(total)}.\n\n"
        f"Available social categories:\n"
        f"{sorted(seepc[social_col].dropna().unique())}"
    )


# ============================================================
# CLEAN DISTRICT NAMES
# ============================================================

total["district"] = (
    total[
        district_col
    ]
    .astype(str)
    .str.strip()
)


heat["district"] = (
    heat[
        heat_district_col
    ]
    .astype(str)
    .str.strip()
)


# ============================================================
# SELECT PRIMARY VARIABLES
# ============================================================

analysis = total[
    [
        "district",
        age65_col,
        male_disability_col,
        female_disability_col,
        hut_col,
        shell_col,
        agri_col,
        construction_col,
        money_lender_col,
        tap_col,
        electricity_col,
        wet_land_col,
    ]
].copy()


analysis = analysis.rename(
    columns={
        age65_col:
            "age65",

        male_disability_col:
            "male_disability",

        female_disability_col:
            "female_disability",

        hut_col:
            "hut_dwelling",

        shell_col:
            "shell_asbestos",

        agri_col:
            "agricultural_labour",

        construction_col:
            "construction_worker",

        money_lender_col:
            "money_lender",

        tap_col:
            "tap_within_house",

        electricity_col:
            "electricity",

        wet_land_col:
            "wet_land",
    }
)


# ============================================================
# PREPARE HEAT DATA
# ============================================================

heat_small = heat[
    [
        "district",
        heat_exposure_col,
    ]
].copy()


heat_small = heat_small.rename(
    columns={
        heat_exposure_col:
            "mean_days_above_40c_per_year"
    }
)


# ============================================================
# MERGE
# ============================================================

analysis = analysis.merge(
    heat_small,
    on="district",
    how="left",
    validate="one_to_one"
)


print(
    "\nMerged districts:",
    len(analysis)
)


if len(analysis) != N_DISTRICTS:

    raise ValueError(
        f"Expected {N_DISTRICTS} districts after merge, "
        f"found {len(analysis)}."
    )


# ============================================================
# CHECK MISSING HEAT DATA
# ============================================================

missing_heat = analysis[
    analysis[
        "mean_days_above_40c_per_year"
    ].isna()
]


if len(missing_heat) > 0:

    print(
        "\nMissing heat data for:"
    )

    print(
        missing_heat[
            "district"
        ].tolist()
    )

    raise ValueError(
        "Heat data missing for one or more districts."
    )


# ============================================================
# CONVERT TO NUMERIC
# ============================================================

numeric_columns = [
    "age65",
    "male_disability",
    "female_disability",
    "hut_dwelling",
    "shell_asbestos",
    "agricultural_labour",
    "construction_worker",
    "money_lender",
    "tap_within_house",
    "electricity",
    "wet_land",
    "mean_days_above_40c_per_year",
]


for column in numeric_columns:

    analysis[column] = pd.to_numeric(
        analysis[column],
        errors="coerce"
    )


# ============================================================
# CHECK MISSING VALUES
# ============================================================

missing_counts = analysis[
    numeric_columns
].isna().sum()


missing_counts = missing_counts[
    missing_counts > 0
]


if len(missing_counts) > 0:

    print(
        "\nMissing values detected:"
    )

    print(
        missing_counts
    )

    raise ValueError(
        "Missing values found in HVI variables."
    )


# ============================================================
# EXPOSURE
# ============================================================

analysis[
    "z_heat"
] = zscore(
    analysis[
        "mean_days_above_40c_per_year"
    ]
)


# ============================================================
# SENSITIVITY
# ============================================================

analysis[
    "z_age65"
] = zscore(
    analysis[
        "age65"
    ]
)


analysis[
    "z_male_disability"
] = zscore(
    analysis[
        "male_disability"
    ]
)


analysis[
    "z_female_disability"
] = zscore(
    analysis[
        "female_disability"
    ]
)


analysis[
    "disability_subindex"
] = (
    analysis[
        "z_male_disability"
    ]
    +
    analysis[
        "z_female_disability"
    ]
) / 2


# ============================================================
# MATERIAL / OCCUPATIONAL VARIABLES
# ============================================================

material_variables = [
    "hut_dwelling",
    "shell_asbestos",
    "agricultural_labour",
    "construction_worker",
    "money_lender",
]


for column in material_variables:

    analysis[
        f"z_{column}"
    ] = zscore(
        analysis[column]
    )


# ============================================================
# PROTECTIVE VARIABLES
#
# Reverse-coded so higher = more vulnerable
# ============================================================

protective_variables = [
    "tap_within_house",
    "electricity",
    "wet_land",
]


for column in protective_variables:

    analysis[
        f"z_{column}_deficit"
    ] = (
        -1
        *
        zscore(
            analysis[column]
        )
    )


# ============================================================
# DOMAIN SCORES
# ============================================================

analysis[
    "domain_exposure"
] = analysis[
    "z_heat"
]


analysis[
    "domain_sensitivity"
] = analysis[
    [
        "z_age65",
        "disability_subindex",
    ]
].mean(
    axis=1
)


analysis[
    "domain_material_occupational"
] = analysis[
    [
        "z_hut_dwelling",
        "z_shell_asbestos",
        "z_agricultural_labour",
        "z_construction_worker",
        "z_money_lender",
    ]
].mean(
    axis=1
)


analysis[
    "domain_adaptive_capacity_deficit"
] = analysis[
    [
        "z_tap_within_house_deficit",
        "z_electricity_deficit",
        "z_wet_land_deficit",
    ]
].mean(
    axis=1
)


# ============================================================
# PRIMARY HVI
#
# Equal weighting of four domains
# ============================================================

analysis[
    "hvi_raw"
] = analysis[
    [
        "domain_exposure",
        "domain_sensitivity",
        "domain_material_occupational",
        "domain_adaptive_capacity_deficit",
    ]
].mean(
    axis=1
)


# ============================================================
# RESCALE TO 0-100
# ============================================================

analysis[
    "hvi"
] = rescale_0_100(
    analysis[
        "hvi_raw"
    ]
)


# ============================================================
# RANK
# ============================================================

analysis[
    "hvi_rank"
] = (
    analysis[
        "hvi"
    ]
    .rank(
        ascending=False,
        method="min"
    )
    .astype(int)
)


# ============================================================
# SORT
# ============================================================

analysis = (
    analysis
    .sort_values(
        [
            "hvi",
            "district",
        ],
        ascending=[
            False,
            True,
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# MAIN OUTPUT
# ============================================================

main_output = analysis[
    [
        "district",
        "mean_days_above_40c_per_year",
        "domain_exposure",
        "domain_sensitivity",
        "domain_material_occupational",
        "domain_adaptive_capacity_deficit",
        "hvi_raw",
        "hvi",
        "hvi_rank",
    ]
].copy()


# ============================================================
# SAVE OUTPUTS
# ============================================================

main_file = (
    TABLES
    / "caste_blind_hvi_reproduced.csv"
)


domain_file = (
    TABLES
    / "caste_blind_hvi_domains.csv"
)


main_output.to_csv(
    main_file,
    index=False
)


analysis.to_csv(
    domain_file,
    index=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 72)
print("PRIMARY CASTE-BLIND HVI")
print("=" * 72)


print(
    main_output[
        [
            "hvi_rank",
            "district",
            "hvi",
            "mean_days_above_40c_per_year",
        ]
    ]
    .head(10)
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


print("\nLowest-ranked districts:")


print(
    main_output[
        [
            "hvi_rank",
            "district",
            "hvi",
        ]
    ]
    .tail(5)
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)


# ============================================================
# REPRODUCTION CHECK
#
# The archived HVI is used only for verification.
# It is not used to calculate the reproduced HVI.
# ============================================================

archived_file = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "final"
    / "caste_blind_hvi.csv"
)


if archived_file.exists():

    print("\n" + "=" * 72)
    print("REPRODUCTION CHECK")
    print("=" * 72)

    archived = pd.read_csv(
        archived_file
    )


    archived_district_col = find_column(
        archived,
        [
            "district",
            "district_name",
        ],
        "district in archived HVI"
    )


    archived_hvi_col = find_column(
        archived,
        [
            "hvi",
            "hvi_score",
            "hvi_0_100",
            "caste_blind_hvi",
        ],
        "HVI score in archived file"
    )


    archived_small = archived[
        [
            archived_district_col,
            archived_hvi_col,
        ]
    ].copy()


    archived_small = archived_small.rename(
        columns={
            archived_district_col:
                "district",

            archived_hvi_col:
                "hvi_archived",
        }
    )


    check = main_output[
        [
            "district",
            "hvi",
            "hvi_rank",
        ]
    ].merge(
        archived_small,
        on="district",
        how="inner",
        validate="one_to_one"
    )


    check[
        "absolute_difference"
    ] = (
        check[
            "hvi"
        ]
        -
        check[
            "hvi_archived"
        ]
    ).abs()


    print(
        "Districts compared:",
        len(check)
    )


    print(
        "Maximum absolute HVI difference:",
        f"{check['absolute_difference'].max():.6f}"
    )


    print(
        "Mean absolute HVI difference:",
        f"{check['absolute_difference'].mean():.6f}"
    )


    spearman = (
        check[
            [
                "hvi",
                "hvi_archived",
            ]
        ]
        .corr(
            method="spearman"
        )
        .iloc[
            0,
            1
        ]
    )


    print(
        "Spearman correlation:",
        f"{spearman:.6f}"
    )


    check_file = (
        TABLES
        / "caste_blind_hvi_reproduction_check.csv"
    )


    check.to_csv(
        check_file,
        index=False
    )


    print(
        "Saved reproduction check:",
        check_file
    )


# ============================================================
# FINISH
# ============================================================

print("\n" + "=" * 72)
print("FILES CREATED")
print("=" * 72)

print(
    main_file
)

print(
    domain_file
)

print(
    "\n01_build_caste_blind_hvi.py completed successfully."
)