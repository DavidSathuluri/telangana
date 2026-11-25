"""
04_robustness_checks.py

Expanded robustness suite for the Telangana caste-conscious heat
vulnerability analysis.

Checks
------
1. Primary HVI reproduction against archived final HVI
2. Four main HVI specifications (A-D)
3. Fixed-weight leave-one-indicator-out analysis
4. Alternative normalization
5. Leave-one-district-out SC+ST vs HVI association
6. Compositional log-ratio sensitivity analysis
7. Caste-specific HVI robustness:
   - primary equal-domain with wet land
   - equal-domain without wet land
   - equal-indicator with wet land
   - equal-indicator without wet land
8. Leave-one-indicator-out caste-specific gap sensitivity

Outputs
-------
results/robustness/robustness_summary.csv
results/robustness/hvi_models_A_to_D.csv
results/robustness/hvi_model_rank_correlations.csv
results/robustness/leave_one_indicator_out_primary_hvi.csv
results/robustness/leave_one_district_out_scst_hvi.csv
results/robustness/compositional_caste_share.csv
results/robustness/caste_specific_model_sensitivity.csv
results/robustness/caste_specific_leave_one_indicator_out.csv
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

from config import (
    SEEPC_MASTER,
    HEAT_METRICS,
    CASTE_COMPOSITION,
    CASTE_BLIND_HVI,
    TABLES,
    ROBUSTNESS,
    N_DISTRICTS,
)

ROBUSTNESS.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        raise ValueError("Cannot standardize constant or missing series.")
    return (s - s.mean()) / sd


def rescale_0_100(s):
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        raise ValueError("Cannot rescale invalid or constant series.")
    return (s - lo) / (hi - lo) * 100


def rank_spearman(a, b):
    return spearmanr(a, b).statistic


def find_col(df, names, label):
    lookup = {c.lower().strip(): c for c in df.columns}
    for n in names:
        key = n.lower().strip()
        if key in lookup:
            return lookup[key]
    raise KeyError(
        f"Could not find {label}. Tried {names}. "
        f"Available columns: {list(df.columns)}"
    )


def safe_wilcoxon(values):
    values = pd.Series(values).dropna()
    if len(values) == 0:
        return np.nan, np.nan
    if np.allclose(values, 0):
        return 0.0, 1.0
    result = wilcoxon(values, alternative="two-sided", zero_method="wilcox")
    return float(result.statistic), float(result.pvalue)


def make_total_analysis_table():
    """Recreate 33-district total-population analysis table."""

    seepc = pd.read_csv(SEEPC_MASTER)
    heat = pd.read_csv(HEAT_METRICS)

    district_col = find_col(seepc, ["district"], "district")
    social_col = find_col(seepc, ["social_category"], "social category")

    seepc["district"] = seepc[district_col].astype(str).str.strip()
    seepc["social_clean"] = seepc[social_col].astype(str).str.strip().str.lower()

    total = seepc[seepc["social_clean"] == "total"].copy()

    if len(total) != N_DISTRICTS:
        raise ValueError(f"Expected {N_DISTRICTS} total rows, found {len(total)}")

    heat_district = find_col(heat, ["district"], "heat district")
    heat["district"] = heat[heat_district].astype(str).str.strip()

    heat_primary = find_col(
        heat,
        ["mean_days_above_40c_per_year"],
        "mean annual days above 40 C",
    )

    heat_alt = None
    for candidate in [
        "p95_tmax_c",
        "p95_tmax",
        "tmax_p95_c",
        "p95",
        "mean_tmax_c",
        "mean_tmax",
    ]:
        if candidate in heat.columns:
            heat_alt = candidate
            break

    df = total[
        [
            "district",
            "age65",
            "disabled_male",
            "disabled_female",
            "hut_dwelling",
            "shell_asbestos",
            "agricultural_labour",
            "construction_worker",
            "money_lender",
            "tap_within_house",
            "electricity",
            "wet_land",
        ]
    ].copy()

    heat_keep = ["district", heat_primary]
    if heat_alt is not None and heat_alt != heat_primary:
        heat_keep.append(heat_alt)

    h = heat[heat_keep].copy()
    h = h.rename(columns={heat_primary: "heat_primary"})
    if heat_alt is not None and heat_alt != heat_primary:
        h = h.rename(columns={heat_alt: "heat_alternative"})
    else:
        h["heat_alternative"] = h["heat_primary"]

    df = df.merge(h, on="district", how="left", validate="one_to_one")

    return df


def prepare_oriented_components(df, heat_column="heat_primary"):
    """Create standardized, vulnerability-oriented components."""

    out = df.copy()

    out["z_heat"] = zscore(out[heat_column])
    out["z_age65"] = zscore(out["age65"])
    out["z_disabled_male"] = zscore(out["disabled_male"])
    out["z_disabled_female"] = zscore(out["disabled_female"])
    out["disability_subindex"] = (
        out["z_disabled_male"] + out["z_disabled_female"]
    ) / 2

    for c in [
        "hut_dwelling",
        "shell_asbestos",
        "agricultural_labour",
        "construction_worker",
        "money_lender",
    ]:
        out[f"z_{c}"] = zscore(out[c])

    for c in ["tap_within_house", "electricity", "wet_land"]:
        out[f"z_{c}_deficit"] = -zscore(out[c])

    return out


def compute_domain_hvi(df, include_wet=True):
    """Equal four-domain HVI from already-oriented components."""

    adaptive_cols = [
        "z_tap_within_house_deficit",
        "z_electricity_deficit",
    ]
    if include_wet:
        adaptive_cols.append("z_wet_land_deficit")

    out = df.copy()

    out["domain_exposure"] = out["z_heat"]
    out["domain_sensitivity"] = out[
        ["z_age65", "disability_subindex"]
    ].mean(axis=1)

    out["domain_material"] = out[
        [
            "z_hut_dwelling",
            "z_shell_asbestos",
            "z_agricultural_labour",
            "z_construction_worker",
            "z_money_lender",
        ]
    ].mean(axis=1)

    out["domain_adaptive"] = out[adaptive_cols].mean(axis=1)

    out["hvi_raw"] = out[
        [
            "domain_exposure",
            "domain_sensitivity",
            "domain_material",
            "domain_adaptive",
        ]
    ].mean(axis=1)

    out["hvi"] = rescale_0_100(out["hvi_raw"])

    return out


def compute_equal_indicator_hvi(df, include_wet=True):
    """Equal weight all underlying vulnerability-oriented components."""

    cols = [
        "z_heat",
        "z_age65",
        "disability_subindex",
        "z_hut_dwelling",
        "z_shell_asbestos",
        "z_agricultural_labour",
        "z_construction_worker",
        "z_money_lender",
        "z_tap_within_house_deficit",
        "z_electricity_deficit",
    ]

    if include_wet:
        cols.append("z_wet_land_deficit")

    out = df.copy()
    out["hvi_raw"] = out[cols].mean(axis=1)
    out["hvi"] = rescale_0_100(out["hvi_raw"])

    return out


def caste_specific_base():
    """Create 132-row SC/ST/BC/OC dataset with common district heat."""

    seepc = pd.read_csv(SEEPC_MASTER)
    heat = pd.read_csv(HEAT_METRICS)

    seepc["district"] = seepc["district"].astype(str).str.strip()
    seepc["group_raw"] = seepc["social_category"].astype(str).str.strip().str.lower()

    mapping = {
        "sc": "SC",
        "st": "ST",
        "bc_all": "BC",
        "oc": "OC",
    }

    df = seepc[seepc["group_raw"].isin(mapping)].copy()
    df["group"] = df["group_raw"].map(mapping)

    keep = [
        "district",
        "group",
        "age65",
        "disabled_male",
        "disabled_female",
        "hut_dwelling",
        "shell_asbestos",
        "agricultural_labour",
        "construction_worker",
        "money_lender",
        "tap_within_house",
        "electricity",
        "wet_land",
    ]
    df = df[keep].copy()

    heat["district"] = heat["district"].astype(str).str.strip()
    h = heat[["district", "mean_days_above_40c_per_year"]].rename(
        columns={"mean_days_above_40c_per_year": "heat_primary"}
    )

    df = df.merge(h, on="district", how="left", validate="many_to_one")

    if len(df) != N_DISTRICTS * 4:
        raise ValueError(f"Expected {N_DISTRICTS*4} caste rows, found {len(df)}")

    return df


def prepare_caste_specific_components(df):
    out = df.copy()

    out["z_heat"] = zscore(out["heat_primary"])
    out["z_age65"] = zscore(out["age65"])
    out["z_disabled_male"] = zscore(out["disabled_male"])
    out["z_disabled_female"] = zscore(out["disabled_female"])
    out["disability_subindex"] = (
        out["z_disabled_male"] + out["z_disabled_female"]
    ) / 2

    for c in [
        "hut_dwelling",
        "shell_asbestos",
        "agricultural_labour",
        "construction_worker",
        "money_lender",
    ]:
        out[f"z_{c}"] = zscore(out[c])

    for c in ["tap_within_house", "electricity", "wet_land"]:
        out[f"z_{c}_deficit"] = -zscore(out[c])

    return out


def summarize_caste_gaps(df, model_name):
    wide = df.pivot(index="district", columns="group", values="hvi")
    rows = []

    for group in ["SC", "ST", "BC"]:
        gap = wide[group] - wide["OC"]
        stat, p = safe_wilcoxon(gap)

        rows.append(
            {
                "model": model_name,
                "group": group,
                "mean_gap_vs_oc": gap.mean(),
                "median_gap_vs_oc": gap.median(),
                "districts_above_oc": int((gap > 0).sum()),
                "districts_below_oc": int((gap < 0).sum()),
                "wilcoxon_statistic": stat,
                "p_value": p,
            }
        )

    tmp = pd.DataFrame(rows)
    tmp["p_bonferroni"] = multipletests(
        tmp["p_value"], method="bonferroni"
    )[1]

    most = (
        df.sort_values(["district", "hvi"], ascending=[True, False])
        .groupby("district", as_index=False)
        .first()[["district", "group", "hvi"]]
    )

    counts = most["group"].value_counts().to_dict()

    for key in ["SC", "ST", "BC", "OC"]:
        tmp[f"most_vulnerable_{key}_districts"] = counts.get(key, 0)

    return tmp


# ============================================================
# START
# ============================================================

print("\n" + "=" * 78)
print("04 — EXPANDED ROBUSTNESS CHECKS")
print("=" * 78)

summary_rows = []


# ============================================================
# 1. PRIMARY HVI REPRODUCTION
# ============================================================

primary = pd.read_csv(TABLES / "caste_blind_hvi_reproduced.csv")
primary["district"] = primary["district"].astype(str).str.strip()

if CASTE_BLIND_HVI.exists():
    archived = pd.read_csv(CASTE_BLIND_HVI)
    archived["district"] = archived["district"].astype(str).str.strip()

    archived_hvi_col = (
        "hvi" if "hvi" in archived.columns else "hvi_score"
    )

    chk = primary[["district", "hvi"]].merge(
        archived[["district", archived_hvi_col]].rename(
            columns={archived_hvi_col: "hvi_archived"}
        ),
        on="district",
        validate="one_to_one",
    )

    chk["abs_diff"] = (chk["hvi"] - chk["hvi_archived"]).abs()

    summary_rows.append(
        {
            "check": "Primary HVI reproduction",
            "metric": "max_absolute_difference",
            "value": chk["abs_diff"].max(),
        }
    )
    summary_rows.append(
        {
            "check": "Primary HVI reproduction",
            "metric": "spearman_rank_correlation",
            "value": rank_spearman(chk["hvi"], chk["hvi_archived"]),
        }
    )


# ============================================================
# 2. MODELS A-D
# ============================================================

total = make_total_analysis_table()

A_components = prepare_oriented_components(total, "heat_primary")
C_components = prepare_oriented_components(total, "heat_alternative")

model_A = compute_domain_hvi(A_components, include_wet=True)
model_B = compute_domain_hvi(A_components, include_wet=False)
model_C = compute_domain_hvi(C_components, include_wet=True)
model_D = compute_equal_indicator_hvi(A_components, include_wet=True)

models = (
    model_A[["district", "hvi"]]
    .rename(columns={"hvi": "model_A"})
    .merge(
        model_B[["district", "hvi"]].rename(columns={"hvi": "model_B"}),
        on="district",
        validate="one_to_one",
    )
    .merge(
        model_C[["district", "hvi"]].rename(columns={"hvi": "model_C"}),
        on="district",
        validate="one_to_one",
    )
    .merge(
        model_D[["district", "hvi"]].rename(columns={"hvi": "model_D"}),
        on="district",
        validate="one_to_one",
    )
)

models.to_csv(ROBUSTNESS / "hvi_models_A_to_D.csv", index=False)

model_cols = ["model_A", "model_B", "model_C", "model_D"]

corr_rows = []
for i, a in enumerate(model_cols):
    for b in model_cols[i + 1:]:
        rho = rank_spearman(models[a], models[b])
        corr_rows.append({"model_1": a, "model_2": b, "spearman_rho": rho})

corr_df = pd.DataFrame(corr_rows)
corr_df.to_csv(
    ROBUSTNESS / "hvi_model_rank_correlations.csv",
    index=False,
)

summary_rows.append(
    {
        "check": "Models A-D",
        "metric": "minimum_pairwise_spearman",
        "value": corr_df["spearman_rho"].min(),
    }
)
summary_rows.append(
    {
        "check": "Models A-D",
        "metric": "maximum_pairwise_spearman",
        "value": corr_df["spearman_rho"].max(),
    }
)


# ============================================================
# 3. FIXED-WEIGHT LEAVE-ONE-INDICATOR-OUT PRIMARY HVI
# ============================================================

component_cols = {
    "heat": "z_heat",
    "age65": "z_age65",
    "disability": "disability_subindex",
    "hut_dwelling": "z_hut_dwelling",
    "shell_asbestos": "z_shell_asbestos",
    "agricultural_labour": "z_agricultural_labour",
    "construction_worker": "z_construction_worker",
    "money_lender": "z_money_lender",
    "tap_within_house": "z_tap_within_house_deficit",
    "electricity": "z_electricity_deficit",
    "wet_land": "z_wet_land_deficit",
}

# Fixed primary weights implied by equal domain weighting.
weights = {
    "heat": 0.25,
    "age65": 0.125,
    "disability": 0.125,
    "hut_dwelling": 0.05,
    "shell_asbestos": 0.05,
    "agricultural_labour": 0.05,
    "construction_worker": 0.05,
    "money_lender": 0.05,
    "tap_within_house": 1 / 12,
    "electricity": 1 / 12,
    "wet_land": 1 / 12,
}

base = A_components.copy()

baseline_raw = sum(
    base[component_cols[k]] * weights[k]
    for k in weights
)
baseline = rescale_0_100(baseline_raw)

loo_indicator_rows = []

baseline_rank = pd.Series(baseline, index=base["district"])

for omitted in weights:
    remaining_weight_sum = sum(
        w for k, w in weights.items() if k != omitted
    )

    raw = sum(
        base[component_cols[k]] * weights[k]
        for k in weights
        if k != omitted
    ) / remaining_weight_sum

    hvi = rescale_0_100(raw)

    rho = rank_spearman(baseline, hvi)

    tmp = pd.DataFrame(
        {
            "district": base["district"],
            "baseline_hvi": baseline,
            "loo_hvi": hvi,
        }
    )

    baseline_top10 = set(
        tmp.nlargest(10, "baseline_hvi")["district"]
    )
    loo_top10 = set(
        tmp.nlargest(10, "loo_hvi")["district"]
    )

    loo_indicator_rows.append(
        {
            "omitted_indicator": omitted,
            "spearman_rho": rho,
            "top10_overlap": len(baseline_top10 & loo_top10),
        }
    )

loo_ind = pd.DataFrame(loo_indicator_rows)
loo_ind.to_csv(
    ROBUSTNESS / "leave_one_indicator_out_primary_hvi.csv",
    index=False,
)

summary_rows.append(
    {
        "check": "Leave-one-indicator-out primary HVI",
        "metric": "minimum_spearman_rho",
        "value": loo_ind["spearman_rho"].min(),
    }
)
summary_rows.append(
    {
        "check": "Leave-one-indicator-out primary HVI",
        "metric": "minimum_top10_overlap",
        "value": loo_ind["top10_overlap"].min(),
    }
)


# ============================================================
# 4. ALTERNATIVE NORMALIZATION
# ============================================================

alt = A_components.copy()

alt_component_cols = [
    "z_heat",
    "z_age65",
    "disability_subindex",
    "z_hut_dwelling",
    "z_shell_asbestos",
    "z_agricultural_labour",
    "z_construction_worker",
    "z_money_lender",
    "z_tap_within_house_deficit",
    "z_electricity_deficit",
    "z_wet_land_deficit",
]

for c in alt_component_cols:
    alt[c + "_mm"] = rescale_0_100(alt[c])

alt["domain_exposure_mm"] = alt["z_heat_mm"]
alt["domain_sensitivity_mm"] = alt[
    ["z_age65_mm", "disability_subindex_mm"]
].mean(axis=1)
alt["domain_material_mm"] = alt[
    [
        "z_hut_dwelling_mm",
        "z_shell_asbestos_mm",
        "z_agricultural_labour_mm",
        "z_construction_worker_mm",
        "z_money_lender_mm",
    ]
].mean(axis=1)
alt["domain_adaptive_mm"] = alt[
    [
        "z_tap_within_house_deficit_mm",
        "z_electricity_deficit_mm",
        "z_wet_land_deficit_mm",
    ]
].mean(axis=1)

alt["hvi_alt_normalization"] = alt[
    [
        "domain_exposure_mm",
        "domain_sensitivity_mm",
        "domain_material_mm",
        "domain_adaptive_mm",
    ]
].mean(axis=1)

alt["hvi_alt_normalization"] = rescale_0_100(
    alt["hvi_alt_normalization"]
)

alt_check = primary[["district", "hvi"]].merge(
    alt[["district", "hvi_alt_normalization"]],
    on="district",
    validate="one_to_one",
)

alt_rho = rank_spearman(
    alt_check["hvi"],
    alt_check["hvi_alt_normalization"],
)

summary_rows.append(
    {
        "check": "Alternative normalization",
        "metric": "spearman_rank_correlation",
        "value": alt_rho,
    }
)


# ============================================================
# 5. LEAVE-ONE-DISTRICT-OUT SC+ST ASSOCIATION
# ============================================================

comp = pd.read_csv(CASTE_COMPOSITION)
comp["district"] = comp["district"].astype(str).str.strip()

share_cols = ["sc_share", "st_share", "bc_share", "oc_share"]

if comp[share_cols].max().max() <= 1.5:
    comp[share_cols] = comp[share_cols] * 100

comp["scst_share"] = comp["sc_share"] + comp["st_share"]

merged = primary.merge(
    comp[
        [
            "district",
            "sc_share",
            "st_share",
            "bc_share",
            "oc_share",
            "scst_share",
        ]
    ],
    on="district",
    validate="one_to_one",
)

loo_rows = []

for district in merged["district"]:
    x = merged.loc[merged["district"] != district]
    rho, p = spearmanr(x["scst_share"], x["hvi"])
    loo_rows.append(
        {
            "left_out_district": district,
            "rho": rho,
            "p_value": p,
        }
    )

loo = pd.DataFrame(loo_rows)

loo.to_csv(
    ROBUSTNESS / "leave_one_district_out_scst_hvi.csv",
    index=False,
)

summary_rows.extend(
    [
        {
            "check": "Leave-one-district-out SC+ST association",
            "metric": "minimum_rho",
            "value": loo["rho"].min(),
        },
        {
            "check": "Leave-one-district-out SC+ST association",
            "metric": "maximum_rho",
            "value": loo["rho"].max(),
        },
        {
            "check": "Leave-one-district-out SC+ST association",
            "metric": "number_positive",
            "value": int((loo["rho"] > 0).sum()),
        },
    ]
)


# ============================================================
# 6. COMPOSITIONAL LOG-RATIO SENSITIVITY
# ============================================================

eps = 1e-6

merged["log_scst_over_oc"] = np.log(
    (merged["scst_share"] + eps)
    / (merged["oc_share"] + eps)
)

merged["log_scst_over_bcoc"] = np.log(
    (merged["scst_share"] + eps)
    / (merged["bc_share"] + merged["oc_share"] + eps)
)

comp_rows = []

for label, col in [
    ("log[(SC+ST)/OC]", "log_scst_over_oc"),
    ("log[(SC+ST)/(BC+OC)]", "log_scst_over_bcoc"),
]:
    rho, p = spearmanr(merged[col], merged["hvi"])

    comp_rows.append(
        {
            "transformation": label,
            "spearman_rho": rho,
            "p_value": p,
        }
    )

    summary_rows.append(
        {
            "check": f"Compositional sensitivity {label}",
            "metric": "spearman_rho",
            "value": rho,
        }
    )
    summary_rows.append(
        {
            "check": f"Compositional sensitivity {label}",
            "metric": "p_value",
            "value": p,
        }
    )

pd.DataFrame(comp_rows).to_csv(
    ROBUSTNESS / "compositional_caste_share.csv",
    index=False,
)


# ============================================================
# 7. CASTE-SPECIFIC MODEL SENSITIVITY
# ============================================================

cs_base = caste_specific_base()
cs_components = prepare_caste_specific_components(cs_base)

cs_models = {
    "equal_domain_with_wet_land":
        compute_domain_hvi(cs_components, include_wet=True),

    "equal_domain_without_wet_land":
        compute_domain_hvi(cs_components, include_wet=False),

    "equal_indicator_with_wet_land":
        compute_equal_indicator_hvi(cs_components, include_wet=True),

    "equal_indicator_without_wet_land":
        compute_equal_indicator_hvi(cs_components, include_wet=False),
}

cs_summary_frames = []

for model_name, model_df in cs_models.items():
    cs_summary_frames.append(
        summarize_caste_gaps(model_df, model_name)
    )

cs_sensitivity = pd.concat(
    cs_summary_frames,
    ignore_index=True,
)

cs_sensitivity.to_csv(
    ROBUSTNESS / "caste_specific_model_sensitivity.csv",
    index=False,
)


# ============================================================
# 8. CASTE-SPECIFIC LEAVE-ONE-INDICATOR-OUT
# ============================================================

cs_component_cols = {
    "heat": "z_heat",
    "age65": "z_age65",
    "disability": "disability_subindex",
    "hut_dwelling": "z_hut_dwelling",
    "shell_asbestos": "z_shell_asbestos",
    "agricultural_labour": "z_agricultural_labour",
    "construction_worker": "z_construction_worker",
    "money_lender": "z_money_lender",
    "tap_within_house": "z_tap_within_house_deficit",
    "electricity": "z_electricity_deficit",
    "wet_land": "z_wet_land_deficit",
}

cs_weights = weights.copy()

cs_loo_rows = []

for omitted in cs_weights:
    remaining_weight_sum = sum(
        w for k, w in cs_weights.items()
        if k != omitted
    )

    raw = sum(
        cs_components[cs_component_cols[k]] * cs_weights[k]
        for k in cs_weights
        if k != omitted
    ) / remaining_weight_sum

    tmp = cs_components[["district", "group"]].copy()
    tmp["hvi"] = rescale_0_100(raw)

    wide = tmp.pivot(
        index="district",
        columns="group",
        values="hvi",
    )

    for group in ["SC", "ST", "BC"]:
        gap = wide[group] - wide["OC"]
        stat, p = safe_wilcoxon(gap)

        cs_loo_rows.append(
            {
                "omitted_indicator": omitted,
                "group": group,
                "mean_gap_vs_oc": gap.mean(),
                "median_gap_vs_oc": gap.median(),
                "districts_above_oc": int((gap > 0).sum()),
                "districts_below_oc": int((gap < 0).sum()),
                "wilcoxon_statistic": stat,
                "p_value": p,
            }
        )

cs_loo = pd.DataFrame(cs_loo_rows)

# Bonferroni within each omitted-indicator family of SC/ST/BC tests.
cs_loo["p_bonferroni"] = np.nan

for omitted in cs_loo["omitted_indicator"].unique():
    mask = cs_loo["omitted_indicator"] == omitted
    cs_loo.loc[mask, "p_bonferroni"] = multipletests(
        cs_loo.loc[mask, "p_value"],
        method="bonferroni",
    )[1]

cs_loo.to_csv(
    ROBUSTNESS / "caste_specific_leave_one_indicator_out.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    ROBUSTNESS / "robustness_summary.csv",
    index=False,
)

print("\nPrimary robustness summary:")
print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nModels A-D rank correlations:")
print(
    corr_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nLeave-one-indicator-out primary HVI:")
print(
    loo_ind.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nCaste-specific model sensitivity:")
print(
    cs_sensitivity.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nCaste-specific leave-one-indicator-out:")
print(
    cs_loo.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\n04_robustness_checks.py completed successfully.")
