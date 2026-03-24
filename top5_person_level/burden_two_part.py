from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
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


BINARY_NUMERIC_CANDIDATES = [
    "HCT_0",
    "mean_garpa",
    "nightlight",
    "mean_sea1a",
    "Age_at_baseline",
    "mean_wt",
    "mean_ht",
    "Latitude",
    "Longitude",
]

POSITIVE_NUMERIC_CANDIDATES = [
    "mean_gbp",
    "mean_rain_lag1",
    "mean_ndvi_mean_lag1",
    "HCT_0",
    "Age_at_baseline",
    "mean_wt",
    "mean_ht",
]

CATEGORICAL_CANDIDATES = ["village_std", "risk_area_on_village", "sex_std"]


def _result_frame(result, exponentiate: bool = False) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "term": result.params.index,
            "coef": result.params.values,
            "std_err": result.bse.values,
            "z": getattr(result, "tvalues", pd.Series(index=result.params.index, dtype=float)),
            "p_value": result.pvalues,
        }
    )
    if exponentiate:
        frame["exp_coef"] = np.exp(frame["coef"])
    return frame


def run(input_path: str | Path | None = None, output_dir: str | Path | None = None) -> dict:
    person = build_person_level_frame(input_path)

    binary_numeric = select_covariates(person, BINARY_NUMERIC_CANDIDATES, max_missing=0.4)
    binary_categorical = [col for col in CATEGORICAL_CANDIDATES if col in person.columns]
    binary_required = ["high_infection", *binary_numeric, *binary_categorical]
    binary_df = person[binary_required].dropna(subset=["high_infection"]).copy()
    binary_features = build_feature_table(binary_df, binary_numeric, binary_categorical, scale_numeric=True, add_constant=True)
    binary_result = sm.GLM(binary_df["high_infection"].astype(float), binary_features, family=sm.families.Binomial()).fit(cov_type="HC3")

    positive_numeric = select_covariates(person, POSITIVE_NUMERIC_CANDIDATES, max_missing=0.4)
    positive_categorical = [col for col in CATEGORICAL_CANDIDATES if col in person.columns]
    positive_required = ["log_mean_positive_pPf", "total_positive", *positive_numeric, *positive_categorical]
    positive_df = person[positive_required].copy()
    positive_df = positive_df.loc[positive_df["total_positive"] > 0].dropna(subset=["log_mean_positive_pPf"])
    positive_features = build_feature_table(positive_df, positive_numeric, positive_categorical, scale_numeric=True, add_constant=True)
    positive_result = sm.OLS(positive_df["log_mean_positive_pPf"].astype(float), positive_features).fit(cov_type="HC3")

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "01_person_burden_two_part")
    _result_frame(binary_result, exponentiate=True).to_csv(out_dir / "binary_part_coefficients.csv", index=False)
    _result_frame(positive_result, exponentiate=False).to_csv(out_dir / "positive_part_coefficients.csv", index=False)

    (out_dir / "binary_part_summary.txt").write_text(str(binary_result.summary()), encoding="utf-8")
    (out_dir / "positive_part_summary.txt").write_text(str(positive_result.summary()), encoding="utf-8")

    metadata = {
        "analysis": "person_level_two_part_burden_model",
        "n_study_ids": int(person["study_id"].nunique()),
        "binary_rows": int(len(binary_df)),
        "positive_rows": int(len(positive_df)),
        "high_infection_threshold_median_rate": float(person["infection_rate"].median()),
        "binary_numeric_covariates": binary_numeric,
        "positive_numeric_covariates": positive_numeric,
        "categorical_covariates": binary_categorical,
    }
    save_metadata(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the person-level two-part malaria burden model.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
