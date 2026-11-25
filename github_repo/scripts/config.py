from pathlib import Path


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# DIRECTORIES
# ============================================================

DATA = ROOT / "data"
FINAL = DATA / "final"
EXTERNAL = DATA / "external"

BOUNDARIES = ROOT / "boundaries"

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
ROBUSTNESS = RESULTS / "robustness"

FIGURES = ROOT / "figures"


# ============================================================
# INPUT FILES
# ============================================================

SEEPC_MASTER = FINAL / "seepc_master.csv"

CASTE_COMPOSITION = (
    FINAL
    / "population_composition_by_district.csv"
)

HEAT_METRICS = (
    FINAL
    / "district_heat_metrics_2001_2024.csv"
)

CASTE_BLIND_HVI = (
    FINAL
    / "caste_blind_hvi.csv"
)

CASTE_SPECIFIC_HVI = (
    FINAL
    / "caste_specific_hvi.csv"
)

PM25_DISTRICT = (
    FINAL
    / "district_pm25_2019_2024.csv"
)

JOINT_EXPOSURE = (
    FINAL
    / "joint_heat_pm25_2019_2024.csv"
)

AIRNOW_VALIDATION_YEARLY = (
    FINAL
    / "airnow_crea_point_validation_yearly_2019_2024.csv"
)

AIRNOW_VALIDATION_SUMMARY = (
    FINAL
    / "airnow_crea_point_validation_summary_2019_2024.csv"
)

BOUNDARY_FILE = (
    BOUNDARIES
    / "seepc_33_units.geojson"
)


# ============================================================
# STUDY CONSTANTS
# ============================================================

N_DISTRICTS = 33

SOCIAL_GROUPS = [
    "sc",
    "st",
    "bc_all",
    "oc",
]

HEAT_MONTHS = [
    3,
    4,
    5,
    6,
]


# ============================================================
# CREATE OUTPUT DIRECTORIES IF NEEDED
# ============================================================

TABLES.mkdir(
    parents=True,
    exist_ok=True
)

ROBUSTNESS.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES.mkdir(
    parents=True,
    exist_ok=True
)