from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

from top5_person_level.common import (
    analysis_root,
    build_feature_table,
    build_person_level_frame,
    ensure_output_dir,
    save_metadata,
    select_covariates,
)


NUMERIC_CANDIDATES = [
    "HCT_0",
    "mean_temp_lag3",
    "mean_rain_lag1",
    "mean_ndvi_mean_lag1",
    "mean_gbp_lag2",
    "mean_garpa_lag2",
    "nightlight",
    "Latitude",
    "Longitude",
    "Age_at_baseline",
]

CATEGORICAL_CANDIDATES = ["village_std", "risk_area_on_village", "sex_std"]


def _result_frame(result) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "term": result.params.index,
            "coef": result.params.values,
            "std_err": result.bse.values,
            "z": result.tvalues,
            "p_value": result.pvalues,
        }
    )


def run(input_path: str | Path | None = None, output_dir: str | Path | None = None) -> dict:
    person = build_person_level_frame(input_path)

    numeric_cols = select_covariates(person, NUMERIC_CANDIDATES, max_missing=0.4)
    categorical_cols = [col for col in CATEGORICAL_CANDIDATES if col in person.columns]
    required = ["log_mean_pPf", *numeric_cols, *categorical_cols]
    model_df = person[required].dropna(subset=["log_mean_pPf"]).copy()
    features = build_feature_table(model_df, numeric_cols, categorical_cols, scale_numeric=True, add_constant=True)
    result = sm.OLS(model_df["log_mean_pPf"].astype(float), features).fit(cov_type="HC3")

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "02_person_lagged_climate_spatial")
    coef_df = _result_frame(result)
    coef_df.to_csv(out_dir / "lagged_spatiotemporal_coefficients.csv", index=False)
    coef_df.loc[coef_df["term"].str.contains("lag", na=False)].sort_values("p_value").to_csv(out_dir / "lag_effects_only.csv", index=False)
    (out_dir / "lagged_spatiotemporal_summary.txt").write_text(str(result.summary()), encoding="utf-8")

    metadata = {
        "analysis": "person_level_lagged_climate_spatial_model",
        "n_study_ids": int(model_df.index.size),
        "numeric_covariates": numeric_cols,
        "categorical_covariates": categorical_cols,
    }
    save_metadata(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the person-level lagged climate-spatial burden model.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
