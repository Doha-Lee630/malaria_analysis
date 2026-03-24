from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from top5_advanced.common import (
    add_group_lags,
    analysis_root,
    build_feature_table,
    ensure_output_dir,
    linear_slope,
    load_analysis_frame,
    select_covariates,
    write_json,
)


FIRST_VALUE_CANDIDATES = [
    "HCT_0",
    "HGB_0",
    "RBC_0",
    "PLT_0",
    "WBC_0",
    "Age_at_baseline",
    "age_baseline_std",
    "sex_std",
    "village_std",
    "risk_area_on_village",
    "Latitude",
    "Longitude",
    "Altitude",
    "nightlight",
    "hos_dis_km",
    "art_dis",
    "built_dis",
    "culti",
    "water_veg",
    "poverty_08",
    "pm_25",
    "slope_07",
    "elevation_07",
    "copernicus_dem_30m",
    "soil_Organic_carbon_density",
    "soil_PH",
]

MEAN_VALUE_CANDIDATES = [
    "ageM",
    "gbp",
    "garpa",
    "sea1a",
    "rain",
    "temp",
    "ndvi_mean",
    "ndvi_std_anomaly",
    "ch_total",
    "wt",
    "ht",
    "bmi",
    "cdc_haz",
    "cdc_waz",
    "rain_lag1",
    "rain_lag2",
    "rain_lag3",
    "temp_lag1",
    "temp_lag3",
    "ndvi_mean_lag1",
    "ndvi_mean_lag2",
    "gbp_lag2",
    "garpa_lag2",
]

SD_VALUE_CANDIDATES = [
    "gbp",
    "garpa",
    "sea1a",
    "rain",
    "temp",
    "ndvi_mean",
    "wt",
    "ht",
]


def _first_valid(series: pd.Series):
    cleaned = series.dropna()
    return cleaned.iloc[0] if not cleaned.empty else np.nan


def build_person_level_frame(input_path: str | Path | None = None) -> pd.DataFrame:
    df = load_analysis_frame(input_path)
    df = add_group_lags(df, ["pPf", "rain", "temp", "ndvi_mean", "gbp", "garpa"])

    time_col = "month_index" if "month_index" in df.columns else "visit_order"
    records: list[dict[str, float | int | str]] = []

    for study_id, group in df.groupby("study_id", sort=False):
        group = group.sort_values(time_col).copy()
        positive = pd.to_numeric(group["pPf"], errors="coerce").clip(lower=0)
        positive_only = positive[positive > 0]

        record: dict[str, float | int | str] = {
            "study_id": study_id,
            "obs_count": int(len(group)),
            "any_positive": int(group["ppf_positive"].max()) if "ppf_positive" in group.columns else int((positive > 0).any()),
            "infection_rate": float(group["ppf_positive"].mean()) if "ppf_positive" in group.columns else float((positive > 0).mean()),
            "total_positive": int(group["ppf_positive"].sum()) if "ppf_positive" in group.columns else int((positive > 0).sum()),
            "mean_pPf": float(positive.mean()),
            "median_pPf": float(positive.median()),
            "max_pPf": float(positive.max()),
            "mean_positive_pPf": float(positive_only.mean()) if not positive_only.empty else np.nan,
            "reinfection_count": float(group["reinfection_event"].sum()) if "reinfection_event" in group.columns else np.nan,
            "clearance_count": float(group["clearance_event"].sum()) if "clearance_event" in group.columns else np.nan,
            "slope_log_ppf": linear_slope(group[time_col], group["log_ppf"]) if "log_ppf" in group.columns else np.nan,
        }

        for col in FIRST_VALUE_CANDIDATES:
            if col in group.columns:
                record[col] = _first_valid(group[col])

        for col in MEAN_VALUE_CANDIDATES:
            if col in group.columns:
                values = pd.to_numeric(group[col], errors="coerce")
                record[f"mean_{col}"] = float(values.mean())

        for col in SD_VALUE_CANDIDATES:
            if col in group.columns:
                values = pd.to_numeric(group[col], errors="coerce")
                record[f"sd_{col}"] = float(values.std(ddof=0))

        records.append(record)

    person = pd.DataFrame(records)
    person["log_mean_pPf"] = np.log1p(person["mean_pPf"].clip(lower=0))
    person["log_mean_positive_pPf"] = np.log1p(person["mean_positive_pPf"].clip(lower=0))
    median_rate = person["infection_rate"].median()
    person["high_infection"] = (person["infection_rate"] > median_rate).astype(int)
    person["log_obs_count"] = np.log(person["obs_count"].clip(lower=1))
    return person


def save_metadata(path: str | Path, payload: dict) -> None:
    write_json(path, payload)


__all__ = [
    "analysis_root",
    "build_feature_table",
    "build_person_level_frame",
    "ensure_output_dir",
    "save_metadata",
    "select_covariates",
]
