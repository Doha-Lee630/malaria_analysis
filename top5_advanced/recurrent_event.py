from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from top5_advanced.common import (
    add_group_lags,
    analysis_root,
    build_feature_table,
    ensure_output_dir,
    load_analysis_frame,
    prepare_hct_covariate,
    select_covariates,
    write_json,
)


BASE_NUMERIC_CANDIDATES = [
    "ageM",
    "rain_lag1",
    "temp_lag1",
    "ndvi_mean_lag1",
    "gbp",
    "garpa",
    "sea1a",
    "wt",
    "ht",
    "Latitude",
    "Longitude",
]

CATEGORICAL_CANDIDATES = ["village_std", "risk_area_on_village", "year"]


def numeric_candidates(hct_covariate: str) -> list[str]:
    return [*BASE_NUMERIC_CANDIDATES, hct_covariate]


def build_reinfection_intervals(df: pd.DataFrame, hct_covariate: str) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    sorted_df = df.sort_values(["study_id", "month_index" if "month_index" in df.columns else "visit_order"]).copy()

    for study_id, group in sorted_df.groupby("study_id", sort=False):
        group = group.reset_index(drop=True)
        for idx in range(1, len(group)):
            prev = group.iloc[idx - 1]
            curr = group.iloc[idx]

            if pd.isna(prev.get("ppf_positive")) or pd.isna(curr.get("ppf_positive")):
                continue
            if int(prev["ppf_positive"]) != 0:
                continue

            start = prev["month_index"] if "month_index" in group.columns else prev["visit_order"]
            stop = curr["month_index"] if "month_index" in group.columns else curr["visit_order"]
            if pd.isna(start) or pd.isna(stop):
                continue
            if stop <= start:
                stop = start + 1

            row = {
                "study_id": study_id,
                "start": float(start),
                "stop": float(stop),
                "event": int(curr["ppf_positive"] == 1),
            }

            for col in [*BASE_NUMERIC_CANDIDATES, hct_covariate, *CATEGORICAL_CANDIDATES]:
                if col in group.columns:
                    row[col] = prev.get(col)

            rows.append(row)

    return pd.DataFrame(rows)


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    hct_mode: str = "baseline",
) -> dict:
    df = load_analysis_frame(input_path)
    df, hct_covariate = prepare_hct_covariate(df, hct_mode=hct_mode)
    df = add_group_lags(df, ["rain", "temp", "ndvi_mean"])

    interval_df = build_reinfection_intervals(df, hct_covariate=hct_covariate)
    if interval_df.empty:
        raise ValueError("No recurrent-event intervals could be constructed from the dataset.")

    numeric_cols = select_covariates(interval_df, numeric_candidates(hct_covariate), max_missing=0.45)
    categorical_cols = [col for col in CATEGORICAL_CANDIDATES if col in interval_df.columns]
    interval_df["interval_width"] = interval_df["stop"] - interval_df["start"]
    numeric_cols = [*numeric_cols, "interval_width"]

    required = ["study_id", "start", "stop", "event", *numeric_cols, *categorical_cols]
    model_df = interval_df[required].dropna(subset=["study_id", "start", "stop", "event"]).copy()
    features_no_const = build_feature_table(model_df, numeric_cols, categorical_cols, scale_numeric=True, add_constant=False)
    ctv_df = pd.concat([model_df[["study_id", "start", "stop", "event"]], features_no_const], axis=1)

    engine = "lifelines_cox_time_varying"
    try:
        from lifelines import CoxTimeVaryingFitter

        fitter = CoxTimeVaryingFitter(penalizer=0.05)
        fitter.fit(
            ctv_df,
            id_col="study_id",
            start_col="start",
            stop_col="stop",
            event_col="event",
            show_progress=False,
        )

        summary = fitter.summary.reset_index().rename(columns={"index": "term"})
        summary["hazard_ratio"] = np.exp(summary["coef"])
    except ImportError:
        engine = "statsmodels_discrete_time_fallback"
        features = build_feature_table(model_df, numeric_cols, categorical_cols, scale_numeric=True, add_constant=True)
        gee_model = sm.GEE(
            model_df["event"].astype(float),
            features,
            groups=model_df["study_id"],
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        )
        gee_result = gee_model.fit()
        summary = pd.DataFrame(
            {
                "term": gee_result.params.index,
                "coef": gee_result.params.values,
                "std_err": gee_result.bse.values,
                "z": gee_result.tvalues,
                "p_value": gee_result.pvalues,
            }
        )
        summary["hazard_ratio"] = np.exp(summary["coef"])

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "03_recurrent_event")
    summary.to_csv(out_dir / "recurrent_event_hazard_ratios.csv", index=False)
    with (out_dir / "recurrent_event_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(summary.to_string(index=False))

    metadata = {
        "analysis": "recurrent_event_cox_time_varying",
        "engine": engine,
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "interval_rows": int(len(model_df)),
        "events": int(model_df["event"].sum()),
        "n_study_ids": int(model_df["study_id"].nunique()),
        "numeric_covariates": numeric_cols,
        "categorical_covariates": categorical_cols,
    }
    write_json(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run recurrent reinfection survival analysis.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    parser.add_argument("--hct-mode", default="baseline", choices=["baseline", "cbc_locf"], help="How to represent HCT in the model.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode)


if __name__ == "__main__":
    main()
