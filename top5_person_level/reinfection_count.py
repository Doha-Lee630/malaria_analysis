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


NUMERIC_CANDIDATES = [
    "mean_gbp",
    "HCT_0",
    "mean_garpa",
    "mean_wt",
    "mean_ht",
    "mean_rain_lag1",
    "Age_at_baseline",
    "nightlight",
    "Latitude",
    "Longitude",
]

CATEGORICAL_CANDIDATES = ["village_std", "risk_area_on_village", "sex_std"]


def _result_frame(result) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "term": result.params.index,
            "coef": result.params.values,
            "std_err": result.bse.values,
            "z": result.tvalues,
            "p_value": result.pvalues,
        }
    )
    frame["exp_coef"] = np.exp(frame["coef"])
    return frame


def run(input_path: str | Path | None = None, output_dir: str | Path | None = None) -> dict:
    person = build_person_level_frame(input_path)

    numeric_cols = select_covariates(person, NUMERIC_CANDIDATES, max_missing=0.4)
    categorical_cols = [col for col in CATEGORICAL_CANDIDATES if col in person.columns]
    required = ["reinfection_count", "log_obs_count", *numeric_cols, *categorical_cols]
    model_df = person[required].dropna(subset=["reinfection_count", "log_obs_count"]).copy()
    features = build_feature_table(model_df, numeric_cols, categorical_cols, scale_numeric=True, add_constant=True)
    result = sm.GLM(
        model_df["reinfection_count"].astype(float),
        features,
        family=sm.families.NegativeBinomial(alpha=1.0),
        offset=model_df["log_obs_count"].astype(float),
    ).fit(cov_type="HC3")

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "03_person_reinfection_count")
    _result_frame(result).to_csv(out_dir / "recurrent_event_hazard_ratios.csv", index=False)
    (out_dir / "recurrent_event_summary.txt").write_text(str(result.summary()), encoding="utf-8")

    metadata = {
        "analysis": "person_level_reinfection_count_model",
        "engine": "glm_negative_binomial",
        "n_study_ids": int(model_df.index.size),
        "total_reinfections": int(model_df["reinfection_count"].sum()),
        "numeric_covariates": numeric_cols,
        "categorical_covariates": categorical_cols,
    }
    save_metadata(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the person-level reinfection count model.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
