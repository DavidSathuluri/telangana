"""
08_make_figures.py

Generate reproducible manuscript and supplementary figures.

Figures
-------
Figure_1_caste_blind_HVI
Figure_2_HVI_vs_SCST
Figure_3_caste_mechanism_gaps
Figure_4_caste_specific_HVI
Figure_S1_PM25_joint_exposure
Figure_S2_AirNow_CREA_validation
Figure_S3_joint_exposure_SCST
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib import patheffects
from mpl_toolkits.axes_grid1 import make_axes_locatable

from config import (
    BOUNDARY_FILE,
    CASTE_COMPOSITION,
    PM25_DISTRICT,
    JOINT_EXPOSURE,
    AIRNOW_VALIDATION_YEARLY,
    TABLES,
    ROBUSTNESS,
    FIGURES,
)


# ============================================================
# GLOBAL STYLE
# ============================================================

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
    }
)


# ============================================================
# HELPERS
# ============================================================

def save(fig, name):
    png = FIGURES / f"{name}.png"
    pdf = FIGURES / f"{name}.pdf"

    fig.savefig(
        png,
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", png)
    print("Saved:", pdf)


def district_labels(ax, gdf, fontsize=5.0):
    pts = gdf.geometry.representative_point()

    for (_, row), pt in zip(gdf.iterrows(), pts):
        txt = ax.text(
            pt.x,
            pt.y,
            row["district"],
            ha="center",
            va="center",
            fontsize=fontsize,
            color="black",
            zorder=10,
        )

        txt.set_path_effects(
            [
                patheffects.Stroke(
                    linewidth=1.4,
                    foreground="white",
                ),
                patheffects.Normal(),
            ]
        )


# ============================================================
# LOAD COMMON DATA
# ============================================================

gdf = gpd.read_file(
    BOUNDARY_FILE
)

gdf["district"] = (
    gdf["district"]
    .astype(str)
    .str.strip()
)


hvi = pd.read_csv(
    TABLES
    / "caste_blind_hvi_reproduced.csv"
)

hvi["district"] = (
    hvi["district"]
    .astype(str)
    .str.strip()
)


comp = pd.read_csv(
    CASTE_COMPOSITION
)

comp["district"] = (
    comp["district"]
    .astype(str)
    .str.strip()
)

share_cols = [
    "sc_share",
    "st_share",
    "bc_share",
    "oc_share",
]

if comp[share_cols].max().max() <= 1.5:
    comp[share_cols] = (
        comp[share_cols]
        * 100
    )

comp["scst_share"] = (
    comp["sc_share"]
    +
    comp["st_share"]
)


# ============================================================
# FIGURE 1 — CASTE-BLIND HVI
# ============================================================

m1 = gdf.merge(
    hvi[
        [
            "district",
            "hvi",
        ]
    ],
    on="district",
    validate="one_to_one",
)


fig, ax = plt.subplots(
    figsize=(7.2, 7.4)
)

m1.plot(
    column="hvi",
    ax=ax,
    cmap="YlOrRd",
    edgecolor="white",
    linewidth=0.7,
    legend=True,
)

district_labels(
    ax,
    m1,
    fontsize=5.0,
)

ax.set_title(
    "Caste-blind heat vulnerability index",
    loc="left",
    fontweight="bold",
)

ax.set_axis_off()

save(
    fig,
    "Figure_1_caste_blind_HVI",
)


# ============================================================
# FIGURE 2 — HVI VS SC+ST
# ============================================================

m2 = m1.merge(
    comp[
        [
            "district",
            "scst_share",
        ]
    ],
    on="district",
    validate="one_to_one",
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(13.5, 7.2),
)


m2.plot(
    column="hvi",
    ax=axes[0],
    cmap="YlOrRd",
    edgecolor="white",
    linewidth=0.7,
    legend=True,
)


m2.plot(
    column="scst_share",
    ax=axes[1],
    cmap="PuBuGn",
    edgecolor="white",
    linewidth=0.7,
    legend=True,
)


district_labels(
    axes[0],
    m2,
    fontsize=4.6,
)

district_labels(
    axes[1],
    m2,
    fontsize=4.6,
)


axes[0].set_title(
    "a  Caste-blind HVI",
    loc="left",
    fontweight="bold",
)

axes[1].set_title(
    "b  Combined SC+ST population share (%)",
    loc="left",
    fontweight="bold",
)


for ax in axes:
    ax.set_axis_off()


save(
    fig,
    "Figure_2_HVI_vs_SCST",
)


# ============================================================
# FIGURE 3 — MECHANISM GAPS
# ============================================================

mech = pd.read_csv(
    TABLES
    / "caste_mechanism_gaps_summary.csv"
)


order = [
    "agricultural_labour",
    "shell_asbestos",
    "money_lender",
    "electricity",
    "wet_land",
    "hut_dwelling",
    "construction_worker",
    "tap_within_house",
]


labels = {
    "agricultural_labour":
        "Agricultural labour",

    "shell_asbestos":
        "Shell/asbestos housing",

    "money_lender":
        "Money-lender borrowing",

    "electricity":
        "Electricity deficit",

    "wet_land":
        "Wet-land deficit",

    "hut_dwelling":
        "Hut dwelling",

    "construction_worker":
        "Construction work",

    "tap_within_house":
        "In-house tap deficit",
}


plot = mech[
    mech[
        "group"
    ].isin(
        [
            "SC",
            "ST",
            "BC",
        ]
    )
].copy()


plot["mechanism"] = pd.Categorical(
    plot["mechanism"],
    categories=order,
    ordered=True,
)


plot = plot.sort_values(
    "mechanism"
)


fig, ax = plt.subplots(
    figsize=(8.5, 6.0)
)


y = np.arange(
    len(order)
)

width = 0.24


for i, group in enumerate(
    [
        "SC",
        "ST",
        "BC",
    ]
):

    vals = (
        plot[
            plot[
                "group"
            ]
            ==
            group
        ]
        .set_index(
            "mechanism"
        )
        .reindex(
            order
        )[
            "mean_gap_vs_oc"
        ]
        .to_numpy()
    )


    ax.barh(
        y
        +
        (i - 1)
        *
        width,
        vals,
        height=width,
        label=group,
    )


ax.axvline(
    0,
    linewidth=0.8,
)


ax.set_yticks(
    y
)

ax.set_yticklabels(
    [
        labels[x]
        for x
        in order
    ]
)

ax.invert_yaxis()


ax.set_xlabel(
    "Mean vulnerability-oriented gap relative to OC (percentage points)"
)


ax.set_title(
    "Within-district caste gaps in heat-relevant mechanisms",
    loc="left",
    fontweight="bold",
)


ax.legend(
    frameon=False
)


save(
    fig,
    "Figure_3_caste_mechanism_gaps",
)


# ============================================================
# FIGURE 4 — CASTE-SPECIFIC HVI
# ============================================================

cs = pd.read_csv(
    TABLES
    / "caste_specific_hvi_reproduced.csv"
)


groups = [
    "SC",
    "ST",
    "BC",
    "OC",
]


fig, ax = plt.subplots(
    figsize=(8.0, 5.8)
)


rng = np.random.default_rng(
    42
)


for i, group in enumerate(
    groups
):

    vals = cs.loc[
        cs[
            "group"
        ]
        ==
        group,
        "hvi"
    ].to_numpy()


    jitter = rng.normal(
        0,
        0.035,
        size=len(vals)
    )


    ax.scatter(
        np.full(
            len(vals),
            i
        )
        +
        jitter,
        vals,
        s=24,
        alpha=0.7,
    )


    ax.hlines(
        vals.mean(),
        i - 0.18,
        i + 0.18,
        linewidth=2,
    )


ax.set_xticks(
    range(
        len(groups)
    )
)

ax.set_xticklabels(
    groups
)

ax.set_ylabel(
    "Caste-specific HVI"
)

ax.set_title(
    "Caste-specific heat vulnerability under common district heat exposure",
    loc="left",
    fontweight="bold",
)


save(
    fig,
    "Figure_4_caste_specific_HVI",
)


# ============================================================
# SUPPLEMENTARY FIGURE S1
# PM2.5 + JOINT EXPOSURE
# ============================================================

pm = pd.read_csv(
    PM25_DISTRICT
)

joint = pd.read_csv(
    JOINT_EXPOSURE
)


for df in [
    pm,
    joint,
]:

    df["district"] = (
        df["district"]
        .astype(str)
        .str.strip()
    )


pm_col = (
    "mean_pm25_ug_m3"
    if
    "mean_pm25_ug_m3"
    in
    pm.columns
    else
    "mean_pm25"
)


joint_col = (
    "joint_exposure_score"
    if
    "joint_exposure_score"
    in
    joint.columns
    else
    "joint_score"
)


map_s1 = gdf.merge(
    pm[
        [
            "district",
            pm_col,
        ]
    ],
    on="district",
    validate="one_to_one",
)


map_s1 = map_s1.merge(
    joint[
        [
            "district",
            joint_col,
        ]
    ],
    on="district",
    validate="one_to_one",
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 8.2),
)


ax1, ax2 = axes


div1 = make_axes_locatable(
    ax1
)

cax1 = div1.append_axes(
    "bottom",
    size="4%",
    pad=0.28,
)


div2 = make_axes_locatable(
    ax2
)

cax2 = div2.append_axes(
    "bottom",
    size="4%",
    pad=0.28,
)


map_s1.plot(
    column=pm_col,
    ax=ax1,
    cmap="YlOrRd",
    edgecolor="white",
    linewidth=0.6,
    legend=True,
    cax=cax1,
    legend_kwds={
        "orientation":
            "horizontal",

        "label":
            "Mean PM$_{2.5}$ (µg m$^{-3}$)",
    },
)


map_s1.plot(
    column=joint_col,
    ax=ax2,
    cmap="PuRd",
    edgecolor="white",
    linewidth=0.6,
    legend=True,
    cax=cax2,
    vmin=0,
    vmax=100,
    legend_kwds={
        "orientation":
            "horizontal",

        "label":
            "Joint heat–PM$_{2.5}$ exposure score",
    },
)


district_labels(
    ax1,
    map_s1,
    fontsize=4.6,
)

district_labels(
    ax2,
    map_s1,
    fontsize=4.6,
)


ax1.set_title(
    "a  Mean PM$_{2.5}$ exposure",
    loc="left",
    fontweight="bold",
)


ax2.set_title(
    "b  Joint heat–PM$_{2.5}$ exposure",
    loc="left",
    fontweight="bold",
)


for ax in axes:
    ax.set_axis_off()


fig.suptitle(
    "Supplementary Figure S1 | "
    "PM$_{2.5}$ and joint heat–PM$_{2.5}$ exposure in Telangana",
    fontsize=14,
    fontweight="bold",
    y=0.97,
)


fig.text(
    0.5,
    0.925,
    "March–June 2019–2024; 33 SEEEPC study units",
    ha="center",
)


fig.text(
    0.5,
    0.025,
    (
        "Joint exposure is the equal-weight mean of standardized "
        "district heat exposure and mean PM$_{2.5}$ exposure, "
        "rescaled from 0 to 100."
    ),
    ha="center",
    fontsize=8.5,
)


plt.subplots_adjust(
    left=0.03,
    right=0.97,
    top=0.88,
    bottom=0.12,
    wspace=0.10,
)


save(
    fig,
    "Figure_S1_PM25_joint_exposure",
)


# ============================================================
# SUPPLEMENTARY FIGURE S2
# AIRNOW-CREA VALIDATION
# ============================================================

v = pd.read_csv(
    AIRNOW_VALIDATION_YEARLY
)


v = v.sort_values(
    "year"
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(12.5, 6.3),
)


a, b = axes


a.plot(
    v["year"],
    v["airnow_pm25"],
    marker="o",
    linewidth=2,
    label="AirNow Hyderabad",
)


a.plot(
    v["year"],
    v["crea_pm25"],
    marker="s",
    linestyle="--",
    linewidth=2,
    label="CREA nearest grid cell",
)


a.set_xlabel(
    "Year"
)

a.set_ylabel(
    "PM$_{2.5}$ (µg m$^{-3}$)"
)

a.set_title(
    "a  March–June seasonal mean PM$_{2.5}$",
    loc="left",
    fontweight="bold",
)

a.legend(
    frameon=False
)


b.scatter(
    v["airnow_pm25"],
    v["crea_pm25"],
    s=45,
)


lo = min(
    v["airnow_pm25"].min(),
    v["crea_pm25"].min(),
) - 2


hi = max(
    v["airnow_pm25"].max(),
    v["crea_pm25"].max(),
) + 2


b.plot(
    [
        lo,
        hi,
    ],
    [
        lo,
        hi,
    ],
    linestyle="--",
    linewidth=1,
)


for _, row in v.iterrows():

    b.annotate(
        str(
            int(
                row[
                    "year"
                ]
            )
        ),
        (
            row[
                "airnow_pm25"
            ],
            row[
                "crea_pm25"
            ],
        ),
        xytext=(
            4,
            4,
        ),
        textcoords="offset points",
        fontsize=8,
    )


b.set_xlim(
    lo,
    hi
)

b.set_ylim(
    lo,
    hi
)

b.set_aspect(
    "equal",
    adjustable="box",
)


b.set_xlabel(
    "AirNow seasonal mean PM$_{2.5}$ (µg m$^{-3}$)"
)

b.set_ylabel(
    "CREA nearest-grid seasonal mean PM$_{2.5}$ (µg m$^{-3}$)"
)


b.set_title(
    "b  AirNow vs CREA",
    loc="left",
    fontweight="bold",
)


fig.suptitle(
    "Supplementary Figure S2 | "
    "External consistency assessment of gridded PM$_{2.5}$",
    fontsize=14,
    fontweight="bold",
)


plt.tight_layout(
    rect=[
        0,
        0,
        1,
        0.94,
    ]
)


save(
    fig,
    "Figure_S2_AirNow_CREA_validation",
)


# ============================================================
# SUPPLEMENTARY FIGURE S3
# JOINT EXPOSURE + CASTE COMPOSITION
# ============================================================

joint_s3 = pd.read_csv(
    JOINT_EXPOSURE
)

joint_s3["district"] = (
    joint_s3["district"]
    .astype(str)
    .str.strip()
)


joint_col = (
    "joint_exposure_score"
    if
    "joint_exposure_score"
    in
    joint_s3.columns
    else
    "joint_score"
)


s3 = joint_s3.merge(
    comp[
        [
            "district",
            "scst_share",
        ]
    ],
    on="district",
    validate="one_to_one",
)


spatial_file = (
    ROBUSTNESS
    / "joint_exposure_spatial_results.csv"
)


if spatial_file.exists():

    spatial = pd.read_csv(
        spatial_file
    )

else:

    spatial = pd.DataFrame()


# ------------------------------------------------------------
# Raw correlations
# ------------------------------------------------------------

rho = s3[
    [
        "scst_share",
        joint_col,
    ]
].corr(
    method="spearman"
).iloc[
    0,
    1
]


r = s3[
    [
        "scst_share",
        joint_col,
    ]
].corr(
    method="pearson"
).iloc[
    0,
    1
]


# ------------------------------------------------------------
# Figure layout
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13.5, 6.8),
)


ax1, ax2 = axes


# ------------------------------------------------------------
# PANEL A — Top 10 joint exposure districts
# ------------------------------------------------------------

top10 = (
    s3[
        [
            "district",
            joint_col,
            "scst_share",
        ]
    ]
    .sort_values(
        joint_col,
        ascending=False,
    )
    .head(10)
    .copy()
)


top10 = top10.sort_values(
    joint_col,
    ascending=True,
)


y = np.arange(
    len(top10)
)


ax1.barh(
    y,
    top10[
        joint_col
    ],
)


ax1.set_yticks(
    y
)

ax1.set_yticklabels(
    top10[
        "district"
    ]
)


ax1.set_xlabel(
    "Joint heat–PM$_{2.5}$ exposure score"
)


ax1.set_title(
    "a  Highest joint environmental exposure",
    loc="left",
    fontweight="bold",
)


for i, (_, row) in enumerate(
    top10.iterrows()
):

    ax1.text(
        row[
            joint_col
        ]
        +
        1.0,
        i,
        f"{row['scst_share']:.1f}% SC+ST",
        va="center",
        fontsize=8,
    )


ax1.set_xlim(
    0,
    max(
        110,
        top10[
            joint_col
        ].max()
        +
        15
    )
)


# ------------------------------------------------------------
# PANEL B — SC+ST vs joint exposure
# ------------------------------------------------------------

x = s3[
    "scst_share"
].to_numpy(
    dtype=float
)

yvals = s3[
    joint_col
].to_numpy(
    dtype=float
)


ax2.scatter(
    x,
    yvals,
    s=38,
    alpha=0.8,
)


coef = np.polyfit(
    x,
    yvals,
    1
)

xline = np.linspace(
    x.min(),
    x.max(),
    100,
)

yline = (
    coef[0]
    *
    xline
    +
    coef[1]
)


ax2.plot(
    xline,
    yline,
    linewidth=1.5,
)


label_districts = [
    "Mulugu",
    "Jayashankar Bhupalpally",
    "Kumarambheem Asifabad",
    "Bhadradri Kothagudem",
]


for name in label_districts:

    row = s3[
        s3[
            "district"
        ]
        ==
        name
    ]

    if len(row) == 1:

        row = row.iloc[0]

        ax2.annotate(
            name,
            (
                row[
                    "scst_share"
                ],
                row[
                    joint_col
                ],
            ),
            xytext=(
                5,
                5,
            ),
            textcoords="offset points",
            fontsize=7.5,
        )


ax2.set_xlabel(
    "Combined SC+ST population share (%)"
)

ax2.set_ylabel(
    "Joint heat–PM$_{2.5}$ exposure score"
)


ax2.set_title(
    "b  Joint exposure and caste composition",
    loc="left",
    fontweight="bold",
)


# ------------------------------------------------------------
# Statistics text
# ------------------------------------------------------------

stats_lines = [
    f"Spearman ρ = {rho:.3f}",
    f"Pearson r = {r:.3f}",
]


if len(spatial) > 0:

    try:

        ols_row = spatial[
            spatial[
                "model"
            ]
            ==
            "OLS"
        ].iloc[0]

        lag_row = spatial[
            spatial[
                "model"
            ]
            ==
            "Spatial lag"
        ].iloc[0]

        err_row = spatial[
            spatial[
                "model"
            ]
            ==
            "Spatial error"
        ].iloc[0]


        stats_lines.extend(
            [
                (
                    "OLS: "
                    f"+{ols_row['coef_per_10pp']:.2f} "
                    "points per +10 pp SC+ST"
                ),
                (
                    "Spatial lag: "
                    f"+{lag_row['coef_per_10pp']:.2f} "
                    f"(p={lag_row['p_value']:.3f})"
                ),
                (
                    "Spatial error: "
                    f"+{err_row['coef_per_10pp']:.2f} "
                    f"(p={err_row['p_value']:.3f})"
                ),
                (
                    "Moran's I (joint exposure): "
                    f"{ols_row['moran_i_joint']:.3f}"
                ),
            ]
        )

    except Exception:
        pass


ax2.text(
    0.03,
    0.97,
    "\n".join(
        stats_lines
    ),
    transform=ax2.transAxes,
    ha="left",
    va="top",
    fontsize=8,
    bbox=dict(
        boxstyle="square,pad=0.4",
        facecolor="white",
        edgecolor="0.5",
        linewidth=0.7,
    ),
)


fig.suptitle(
    "Supplementary Figure S3 | "
    "Joint heat–PM$_{2.5}$ exposure and caste composition",
    fontsize=14,
    fontweight="bold",
    y=0.98,
)


fig.text(
    0.5,
    0.02,
    (
        "Joint exposure is an environmental exposure metric, not a "
        "vulnerability index. Spatial models show that the raw "
        "association attenuates after regional spatial dependence is considered."
    ),
    ha="center",
    fontsize=8.5,
)


plt.tight_layout(
    rect=[
        0,
        0.06,
        1,
        0.94,
    ]
)


save(
    fig,
    "Figure_S3_joint_exposure_SCST",
)


print(
    "\n08_make_figures.py completed successfully."
)
