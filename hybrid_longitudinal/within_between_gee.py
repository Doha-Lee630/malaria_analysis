from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from top5_advanced.common import (
    HCT_COLUMN_LABELS,
    add_group_lags,
    analysis_root,
    build_feature_table,
    ensure_output_dir,
    load_analysis_frame,
    prepare_hct_covariate,
    select_covariates,
    write_json,
)


FULL_TIME_VARYING_BASE_CANDIDATES = [
    "gbp_lag1",
    "garpa_lag1",
    "sea1a_lag1",
    "rain_lag1",
    "temp_lag3",
    "ndvi_mean_lag1",
]

FULL_BETWEEN_ONLY_CANDIDATES = [
    "Age_at_baseline",
    "nightlight",
]

TIME_CONTROL_CANDIDATES = [
    "visit_order",
    "season_sin12",
    "season_cos12",
]

CATEGORICAL_CANDIDATES = [
    "sex_std",
    "village_std",
]

MODEL_SPECS = {
    "full": {
        "time_varying_base": FULL_TIME_VARYING_BASE_CANDIDATES,
        "between_only": FULL_BETWEEN_ONLY_CANDIDATES,
        "categorical": CATEGORICAL_CANDIDATES,
        "description": "Broader hybrid model with HCT, lagged antibodies, climate lags, and spatial-lite adjustment.",
    },
    "paper_plt": {
        "time_varying_base": [
            "sea1a_lag1",
            "rain_lag1",
            "temp_lag3",
        ],
        "between_only": [
            "Age_at_baseline",
            "nightlight",
            "PLT_0",
            "cdc_haz",
            "muac",
        ],
        "categorical": CATEGORICAL_CANDIDATES,
        "description": "Parsimonious paper-facing model centered on HCT, SEA-1A lag1, climate lags, baseline platelet count, and nutrition indicators.",
    },
    "paper_haz": {
        "time_varying_base": [
            "sea1a_lag1",
            "rain_lag1",
            "temp_lag3",
        ],
        "between_only": [
            "Age_at_baseline",
            "nightlight",
            "cdc_haz",
        ],
        "categorical": CATEGORICAL_CANDIDATES,
        "description": "Parsimonious paper-facing model centered on HCT, SEA-1A lag1, climate lags, and baseline HAZ.",
    },
    "paper_landcover": {
        "time_varying_base": [
            "sea1a_lag1",
            "ch_total_lag1",
            "temp_lag3",
            "muac_lag1",
            "cdc_haz_lag1",
            "ndvi_mean_lag1",
        ],
        "between_only": [
            "Age_at_baseline",
            "PLT_0",
            "water_veg",
            "slope_07",
            "soil_PH",
            "art_dis",
            "soil_Organic_carbon_density",
            "culti",
            "sparse_veg",
            "built_dis",
        ],
        "categorical": CATEGORICAL_CANDIDATES,
        "description": "Tighter paper-facing model that keeps the main biologic axis and adds a focused land-cover block.",
    },
    "paper_core_env": {
        "time_varying_base": [
            "sea1a_lag1",
            "ch_total_lag1",
            "temp_lag3",
            "muac_lag1",
            "cdc_haz_lag1",
        ],
        "between_only": [
            "Age_at_baseline",
            "PLT_0",
            "water_veg",
            "slope_07",
            "soil_PH",
            "art_dis",
            "soil_Organic_carbon_density",
        ],
        "categorical": CATEGORICAL_CANDIDATES,
        "description": "Paper-facing core model with the selected nutrition and environmental block only.",
    },
}

TERM_LABELS = {
    "HCT_0": "Baseline HCT",
    "HCT_cbc_locf": "Visit-updated HCT (CBC LOCF)",
    "gbp_lag1": "GBP130 lag 1",
    "garpa_lag1": "GARP lag 1",
    "sea1a_lag1": "SEA-1A lag 1",
    "AMA1R20_0": "Baseline AMA1R20",
    "HRPIIR27_0": "Baseline HRPIIR27",
    "rain_lag1": "Rain lag 1",
    "ch_total_lag1": "CHIRPS precipitation lag 1",
    "temp_lag3": "Temp lag 3",
    "ndvi_mean_lag1": "NDVI lag 1",
    "ndvi_std_anomaly_lag1": "NDVI anomaly lag 1",
    "wt_lag1": "Weight lag 1",
    "bmi_lag1": "BMI lag 1",
    "cdc_haz_lag1": "HAZ lag 1",
    "cdc_waz_lag1": "WAZ lag 1",
    "muac_lag1": "MUAC lag 1",
    "Age_at_baseline": "Baseline age",
    "nightlight": "Nightlight",
    "PLT_0": "Baseline platelet count",
    "HGB_0": "Baseline hemoglobin",
    "RBC_0": "Baseline RBC",
    "WBC_0": "Baseline WBC",
    "cdc_haz": "Baseline HAZ",
    "cdc_haz_baseline": "Baseline HAZ",
    "cdc_waz": "Baseline WAZ",
    "muac": "Baseline MUAC",
    "art_dis": "Distance to road/artifact",
    "built_dis": "Built area distance",
    "culti": "Cultivated land fraction",
    "sparse_veg": "Sparse vegetation fraction",
    "wa_dis": "Water distance",
    "water_veg": "Water/vegetation index",
    "hos_dis_km": "Hospital distance (km)",
    "pm_25": "PM2.5",
    "poverty_08": "Poverty index",
    "poverty_08_uncert": "Poverty uncertainty",
    "slope_07": "Slope",
    "elevation_07": "Elevation",
    "Altitude": "Altitude",
    "soil_PH": "Soil pH",
    "soil_Organic_carbon_density": "Soil organic carbon density",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
    "HCT_cbc_locf_between_x_gbp_lag1_between": "HCT x GBP interaction",
    "visit_order": "Visit order",
    "season_sin12": "Season sin(12m)",
    "season_cos12": "Season cos(12m)",
}


def _safe_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def decompose_within_between(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    out = df.copy()
    mapping: dict[str, dict[str, str]] = {}

    for col in columns:
        values = _safe_numeric(out, col)
        group_mean = values.groupby(out["study_id"], sort=False).transform("mean")
        out[f"{col}_between"] = group_mean
        out[f"{col}_within"] = values - group_mean
        mapping[col] = {
            "between": f"{col}_between",
            "within": f"{col}_within",
        }

    return out, mapping


def _fit_gee(
    y: pd.Series,
    x: pd.DataFrame,
    groups: pd.Series,
    family: sm.families.Family,
    time: pd.Series,
) -> tuple[sm.GEEResults, str]:
    ar1_error: Exception | None = None
    try:
        ar1_model = sm.GEE(
            y.astype(float),
            x,
            groups=groups,
            time=time.to_numpy().reshape(-1, 1),
            family=family,
            cov_struct=sm.cov_struct.Autoregressive(grid=True),
        )
        return ar1_model.fit(), "Autoregressive"
    except Exception as exc:  # pragma: no cover - fallback path depends on statsmodels optimizer behavior
        ar1_error = exc

    try:
        exch_model = sm.GEE(
            y.astype(float),
            x,
            groups=groups,
            family=family,
            cov_struct=sm.cov_struct.Exchangeable(),
        )
        return exch_model.fit(), "Exchangeable"
    except Exception as exc:  # pragma: no cover
        if ar1_error is not None:
            raise RuntimeError(f"Both AR1 and Exchangeable GEE fits failed. AR1: {ar1_error}; Exchangeable: {exc}") from exc
        raise


def _result_frame(result: sm.GEEResults, effect_type: str) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "term": result.params.index,
            "coef": result.params.values,
            "std_err": result.bse.values,
            "z": result.tvalues,
            "p_value": result.pvalues,
        }
    )
    frame["effect_type"] = effect_type
    frame["effect"] = np.exp(frame["coef"])
    frame["ci_low"] = np.exp(frame["coef"] - 1.96 * frame["std_err"])
    frame["ci_high"] = np.exp(frame["coef"] + 1.96 * frame["std_err"])
    return frame


def _term_role(term: str) -> str:
    if "_x_" in term:
        return "interaction"
    if term.endswith("_within"):
        return "within_person"
    if term.endswith("_between"):
        return "between_person"
    if term.startswith("village_std_") or term.startswith("sex_std_"):
        return "categorical_adjustment"
    if term == "const":
        return "intercept"
    return "between_only_or_time_control"


def _term_label(term: str) -> str:
    if term in TERM_LABELS:
        return TERM_LABELS[term]
    if term.endswith("_within"):
        base = term[: -len("_within")]
        return f"{TERM_LABELS.get(base, base)} within-person"
    if term.endswith("_between"):
        base = term[: -len("_between")]
        return f"{TERM_LABELS.get(base, base)} between-person"
    if term.startswith("village_std_"):
        return term.replace("village_std_", "Village: ")
    if term.startswith("sex_std_"):
        return term.replace("sex_std_", "Sex: ")
    return TERM_LABELS.get(term, term)


def prepare_hybrid_frame(
    input_path: str | Path | None = None,
    hct_mode: str = "cbc_locf",
    spec: str = "full",
) -> tuple[pd.DataFrame, str, dict[str, dict[str, str]], dict[str, object]]:
    df = load_analysis_frame(input_path)
    df, hct_covariate = prepare_hct_covariate(df, hct_mode=hct_mode)
    if spec not in MODEL_SPECS:
        valid = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Unsupported spec '{spec}'. Expected one of: {valid}.")
    spec_config = MODEL_SPECS[spec]
    df = add_group_lags(df, ["pPf", "rain", "ch_total", "temp", "ndvi_mean", "gbp", "garpa", "sea1a", "cdc_haz", "muac"])

    time_varying_candidates = [hct_covariate, *spec_config["time_varying_base"]]
    time_varying_cols = select_covariates(df, time_varying_candidates, max_missing=0.45)
    hybrid_df, mapping = decompose_within_between(df, time_varying_cols)
    return hybrid_df, hct_covariate, mapping, spec_config


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    hct_mode: str = "cbc_locf",
    spec: str = "full",
) -> dict:
    df, hct_covariate, mapping, spec_config = prepare_hybrid_frame(input_path=input_path, hct_mode=hct_mode, spec=spec)
    time_col = "month_index" if "month_index" in df.columns else "visit_order"

    within_between_numeric = [
        mapped
        for base in mapping.values()
        for mapped in (base["within"], base["between"])
    ]
    between_only_numeric = select_covariates(df, spec_config["between_only"], max_missing=0.35)
    time_controls = [col for col in TIME_CONTROL_CANDIDATES if col in df.columns]
    categorical_cols = [col for col in spec_config["categorical"] if col in df.columns]
    numeric_cols = [*within_between_numeric, *between_only_numeric, *time_controls]

    required = ["study_id", time_col, "ppf_positive", "log_ppf", "reinfection_event", *numeric_cols, *categorical_cols]
    model_df = df[required].dropna(subset=["study_id", "ppf_positive", "log_ppf"]).copy()

    features = build_feature_table(model_df, numeric_cols, categorical_cols, scale_numeric=True, add_constant=True)

    binary_result, binary_cov = _fit_gee(
        model_df["ppf_positive"],
        features,
        model_df["study_id"],
        sm.families.Binomial(),
        model_df[time_col],
    )

    positive_df = model_df.loc[model_df["ppf_positive"] == 1].copy()
    positive_features = features.loc[positive_df.index]
    positive_result, positive_cov = _fit_gee(
        positive_df["log_ppf"],
        positive_features,
        positive_df["study_id"],
        sm.families.Gaussian(),
        positive_df[time_col],
    )

    prev_positive = model_df.groupby("study_id", sort=False)["ppf_positive"].shift(1)
    risk_df = model_df.loc[prev_positive.eq(0)].copy()
    risk_features = features.loc[risk_df.index]
    reinfection_result, reinfection_cov = _fit_gee(
        risk_df["reinfection_event"],
        risk_features,
        risk_df["study_id"],
        sm.families.Binomial(),
        risk_df[time_col],
    )

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "hybrid_longitudinal_main")

    binary_frame = _result_frame(binary_result, "OR")
    positive_frame = _result_frame(positive_result, "Multiplier")
    reinfection_frame = _result_frame(reinfection_result, "OR")

    for frame in (binary_frame, positive_frame, reinfection_frame):
        frame["term_label"] = frame["term"].map(_term_label)
        frame["term_role"] = frame["term"].map(_term_role)

    binary_frame.to_csv(out_dir / "binary_hybrid_coefficients.csv", index=False)
    positive_frame.to_csv(out_dir / "positive_hybrid_coefficients.csv", index=False)
    reinfection_frame.to_csv(out_dir / "reinfection_hybrid_coefficients.csv", index=False)

    with (out_dir / "binary_hybrid_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(str(binary_result.summary()))
    with (out_dir / "positive_hybrid_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(str(positive_result.summary()))
    with (out_dir / "reinfection_hybrid_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(str(reinfection_result.summary()))

    metadata = {
        "analysis": "hybrid_longitudinal_within_between_gee",
        "spec": spec,
        "spec_description": spec_config["description"],
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "hct_label": HCT_COLUMN_LABELS.get(hct_covariate, hct_covariate),
        "time_varying_sources": list(mapping.keys()),
        "decomposition_map": mapping,
        "between_only_covariates": between_only_numeric,
        "time_controls": time_controls,
        "categorical_covariates": categorical_cols,
        "binary_rows": int(len(model_df)),
        "positive_rows": int(len(positive_df)),
        "reinfection_risk_rows": int(len(risk_df)),
        "binary_events": int(model_df["ppf_positive"].sum()),
        "reinfection_events": int(risk_df["reinfection_event"].sum()),
        "n_study_ids": int(model_df["study_id"].nunique()),
        "binary_cov_struct": binary_cov,
        "positive_cov_struct": positive_cov,
        "reinfection_cov_struct": reinfection_cov,
    }
    write_json(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid within-between longitudinal malaria analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    parser.add_argument("--hct-mode", default="cbc_locf", choices=["baseline", "cbc_locf"], help="How to represent HCT over time.")
    parser.add_argument("--spec", default="full", choices=sorted(MODEL_SPECS), help="Model specification.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode, spec=args.spec)


if __name__ == "__main__":
    main()
