from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from top5_advanced.common import (
    add_group_lags,
    analysis_root,
    ensure_output_dir,
    linear_slope,
    load_analysis_frame,
    prepare_hct_covariate,
    write_json,
)


def build_child_trajectory_features(df: pd.DataFrame, hct_covariate: str) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    grouped = df.sort_values(["study_id", "month_index" if "month_index" in df.columns else "visit_order"]).groupby("study_id", sort=False)

    for study_id, group in grouped:
        time = group["month_index"] if "month_index" in group.columns else group["visit_order"]
        record = {
            "study_id": study_id,
            "obs_count": int(len(group)),
            "positive_rate": float(group["ppf_positive"].mean()) if "ppf_positive" in group.columns else np.nan,
            "mean_log_ppf": float(group["log_ppf"].mean()) if "log_ppf" in group.columns else np.nan,
            "sd_log_ppf": float(group["log_ppf"].std(ddof=0)) if "log_ppf" in group.columns else np.nan,
            "slope_log_ppf": linear_slope(time, group["log_ppf"]) if "log_ppf" in group.columns else np.nan,
            "reinfection_count": float(group["reinfection_event"].sum()) if "reinfection_event" in group.columns else np.nan,
            "clearance_count": float(group["clearance_event"].sum()) if "clearance_event" in group.columns else np.nan,
        }

        for marker in ("gbp", "garpa", "sea1a", "rain", "ndvi_mean", "wt", "ht"):
            if marker in group.columns:
                record[f"mean_{marker}"] = float(pd.to_numeric(group[marker], errors="coerce").mean())
                record[f"slope_{marker}"] = linear_slope(time, pd.to_numeric(group[marker], errors="coerce"))

        if hct_covariate in group.columns:
            record[f"mean_{hct_covariate}"] = float(pd.to_numeric(group[hct_covariate], errors="coerce").mean())

        records.append(record)

    return pd.DataFrame(records)


def choose_k(feature_matrix: np.ndarray, random_state: int = 42) -> tuple[int, list[dict[str, float | int]]]:
    diagnostics: list[dict[str, float | int]] = []
    best_k = 2
    best_score = -1.0

    upper = min(6, len(feature_matrix) - 1)
    for k in range(2, upper + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = model.fit_predict(feature_matrix)
        score = silhouette_score(feature_matrix, labels)
        diagnostics.append({"k": k, "silhouette": float(score)})
        if score > best_score:
            best_score = score
            best_k = k

    return best_k, diagnostics


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    hct_mode: str = "baseline",
) -> dict:
    df = load_analysis_frame(input_path)
    df, hct_covariate = prepare_hct_covariate(df, hct_mode=hct_mode)
    df = add_group_lags(df, ["pPf"])

    feature_df = build_child_trajectory_features(df, hct_covariate=hct_covariate)
    model_features = feature_df.drop(columns=["study_id"])

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    imputed = imputer.fit_transform(model_features)
    scaled = scaler.fit_transform(imputed)

    best_k, diagnostics = choose_k(scaled)
    model = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    feature_df["trajectory_cluster"] = model.fit_predict(scaled)

    cluster_profile = feature_df.groupby("trajectory_cluster").mean(numeric_only=True).reset_index()

    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "04_trajectory_clustering")
    feature_df.to_csv(out_dir / "trajectory_cluster_membership.csv", index=False)
    cluster_profile.to_csv(out_dir / "trajectory_cluster_profiles.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out_dir / "k_selection_diagnostics.csv", index=False)

    metadata = {
        "analysis": "trajectory_clustering",
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "n_study_ids": int(feature_df["study_id"].nunique()),
        "selected_k": int(best_k),
        "features_used": [col for col in model_features.columns],
    }
    write_json(out_dir / "metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster longitudinal malaria trajectories.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory for model outputs.")
    parser.add_argument("--hct-mode", default="baseline", choices=["baseline", "cbc_locf"], help="How to represent HCT in the model.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode)


if __name__ == "__main__":
    main()
