# External and large raw data

This lightweight reproducibility repository contains the analysis-ready district-level datasets required to reproduce the manuscript's reported analyses and figures.

Large raw external files are intentionally not committed to GitHub.

## Heat data

The primary heat metric used in the HVI is the district-level mean annual number of March–June days above 40 °C over 2001–2024.

The analysis-ready district heat metrics are included in:

```text
data/final/district_heat_metrics_2001_2024.csv
```

The large raw climate files used during preprocessing are not redistributed here.

## PM2.5 data

The supplementary PM2.5 analysis uses district-level March–June PM2.5 estimates for 2019–2024.

The analysis-ready district dataset is included in:

```text
data/final/district_pm25_2019_2024.csv
```

The large raw gridded PM2.5 NetCDF used during preprocessing is excluded from Git because of file size and source/redistribution considerations.

The district PM2.5 layer was derived from the CREA/Kawano gridded product used in the study.

## AirNow consistency assessment

The repository includes the final annual comparison tables used for the Hyderabad AirNow–CREA consistency assessment:

```text
data/final/airnow_crea_point_validation_yearly_2019_2024.csv
data/final/airnow_crea_point_validation_summary_2019_2024.csv
```

Raw hourly AirNow files are not required to reproduce the reported summary statistics in the lightweight repository.

## Reproducibility scope

This repository is designed to reproduce the manuscript from the included analysis-ready district files.

It does not currently constitute a complete raw-download-to-final-analysis workflow for every external climate and air-pollution product.

This distinction should be retained in repository documentation and manuscript data/code availability statements.
