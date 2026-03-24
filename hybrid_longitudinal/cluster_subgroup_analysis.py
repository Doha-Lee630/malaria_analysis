from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

from hybrid_longitudinal.within_between_gee import (
    _fit_gee,
    _result_frame,
    _term_label,
    _term_role,
    decompose_within_between,
)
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


TIME_CONTROL_CANDIDATES = [
    "visit_order",
    "season_sin12",
    "season_cos12",
]

CATEGORICAL_CANDIDATES = [
    "sex_std",
    "village_std",
]

KEY_TERMS = [
    "HCT_cbc_locf_within",
    "HCT_cbc_locf_between",
    "gbp_lag1_within",
    "gbp_lag1_between",
    "sea1a_lag1_between",
    "ch_total_lag1_between",
    "temp_lag3_within",
    "PLT_0",
    "AMA1R20_0",
    "cdc_haz_baseline",
]


def _first_non_missing(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float("nan")
    return float(values.iloc[0])


def _load_cluster_labels(base_dir: Path) -> tuple[pd.DataFrame, dict[int, str]]:
    membership_path = base_dir / "trajectory_cluster_membership.csv"
    profile_path = base_dir / "trajectory_cluster_profiles.csv"
    membership = pd.read_csv(membership_path)[["study_id", "trajectory_cluster"]].copy()
    membership["study_id"] = membership["study_id"].astype(str)

    profiles = pd.read_csv(profile_path).sort_values("positive_rate").reset_index(drop=True)
    if len(profiles) != 3:
        raise ValueError(f"Expected 3 clusters in {profile_path}, found {len(profiles)}")
    ordered_ids = profiles["trajectory_cluster"].astype(int).tolist()
    label_map = {
        ordered_ids[0]: "low_burden",
        ordered_ids[1]: "moderate_burden",
        ordered_ids[2]: "high_burden",
    }
    membership["cluster_label"] = membership["trajectory_cluster"].astype(int).map(label_map)
    return membership, label_map


def _prepare_frame(input_path: str | Path | None = None, hct_mode: str = "cbc_locf", cluster_dir: str | Path | None = None) -> tuple[pd.DataFrame, str, dict[str, dict[str, str]], dict[int, str]]:
    df = load_analysis_frame(input_path)
    df, hct_covariate = prepare_hct_covariate(df, hct_mode=hct_mode)
    df = add_group_lags(df, ["pPf", "gbp", "sea1a", "ch_total", "temp"])

    time_candidates = [hct_covariate, "gbp_lag1", "sea1a_lag1", "ch_total_lag1", "temp_lag3"]
    time_varying_cols = select_covariates(df, time_candidates, max_missing=0.45)
    hybrid_df, mapping = decompose_within_between(df, time_varying_cols)

    baseline_haz = hybrid_df.groupby("study_id", sort=False)["cdc_haz"].transform(_first_non_missing)
    hybrid_df["cdc_haz_baseline"] = pd.to_numeric(baseline_haz, errors="coerce")

    cluster_base = Path(cluster_dir) if cluster_dir else analysis_root() / "analysis_outputs" / "top5_bundle_cbc_locf_sensitivity" / "04_trajectory_clustering"
    membership, label_map = _load_cluster_labels(cluster_base)
    hybrid_df = hybrid_df.merge(membership, on="study_id", how="left")
    return hybrid_df, hct_covariate, mapping, label_map


def _fit_cluster_model(df: pd.DataFrame, mapping: dict[str, dict[str, str]], out_dir: Path, cluster_name: str) -> dict[str, object]:
    time_col = "month_index" if "month_index" in df.columns else "visit_order"
    within_between_numeric = [
        mapped
        for base in [mapping["HCT_cbc_locf"], mapping["gbp_lag1"], mapping["sea1a_lag1"], mapping["ch_total_lag1"], mapping["temp_lag3"]]
        for mapped in (base["within"], base["between"])
    ]
    between_only_numeric = select_covariates(df, ["Age_at_baseline", "PLT_0", "AMA1R20_0", "cdc_haz_baseline"], max_missing=0.35)
    time_controls = [col for col in TIME_CONTROL_CANDIDATES if col in df.columns]
    categorical_cols = [col for col in CATEGORICAL_CANDIDATES if col in df.columns]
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

    for name, result, effect_type in [
        ("binary", binary_result, "OR"),
        ("positive", positive_result, "Multiplier"),
        ("reinfection", reinfection_result, "OR"),
    ]:
        frame = _result_frame(result, effect_type)
        frame["term_label"] = frame["term"].map(_term_label)
        frame["term_role"] = frame["term"].map(_term_role)
        frame.to_csv(out_dir / f"{cluster_name}_{name}_coefficients.csv", index=False)
        with (out_dir / f"{cluster_name}_{name}_summary.txt").open("w", encoding="utf-8") as handle:
            handle.write(str(result.summary()))

    return {
        "n_study_ids": int(model_df["study_id"].nunique()),
        "binary_rows": int(len(model_df)),
        "positive_rows": int(len(positive_df)),
        "reinfection_risk_rows": int(len(risk_df)),
        "binary_events": int(model_df["ppf_positive"].sum()),
        "reinfection_events": int(risk_df["reinfection_event"].sum()),
        "binary_cov_struct": binary_cov,
        "positive_cov_struct": positive_cov,
        "reinfection_cov_struct": reinfection_cov,
    }


def _key_rows_for_cluster(out_dir: Path, cluster_name: str, outcome: str) -> pd.DataFrame:
    df = pd.read_csv(out_dir / f"{cluster_name}_{outcome}_coefficients.csv")
    out = df.loc[df["term"].isin(KEY_TERMS)].copy()
    out["cluster_label"] = cluster_name
    out["outcome"] = outcome
    return out


def run(
    input_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    hct_mode: str = "cbc_locf",
    cluster_dir: str | Path | None = None,
) -> dict[str, object]:
    df, hct_covariate, mapping, label_map = _prepare_frame(input_path=input_path, hct_mode=hct_mode, cluster_dir=cluster_dir)
    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "hybrid_cluster_subgroups")

    selected_clusters = ["moderate_burden", "high_burden"]
    metadata: dict[str, object] = {
        "analysis": "trajectory_cluster_subgroup_hybrid",
        "hct_mode": hct_mode,
        "hct_covariate": hct_covariate,
        "hct_label": HCT_COLUMN_LABELS.get(hct_covariate, hct_covariate),
        "cluster_id_to_label": {str(k): v for k, v in label_map.items()},
        "selected_clusters": selected_clusters,
        "models": {},
    }

    key_frames: list[pd.DataFrame] = []
    for cluster_name in selected_clusters:
        cluster_df = df.loc[df["cluster_label"] == cluster_name].copy()
        model_meta = _fit_cluster_model(cluster_df, mapping, out_dir, cluster_name)
        metadata["models"][cluster_name] = model_meta
        for outcome in ["binary", "positive", "reinfection"]:
            key_frames.append(_key_rows_for_cluster(out_dir, cluster_name, outcome))

    key_df = pd.concat(key_frames, ignore_index=True)
    key_df.to_csv(out_dir / "cluster_subgroup_key_terms.csv", index=False)
    write_json(out_dir / "metadata.json", metadata)
    _write_report(out_dir, metadata, key_df)
    return metadata


def _read_value(key_df: pd.DataFrame, cluster_name: str, outcome: str, term: str, column: str) -> float | None:
    sub = key_df.loc[
        (key_df["cluster_label"] == cluster_name) & (key_df["outcome"] == outcome) & (key_df["term"] == term),
        column,
    ]
    if sub.empty:
        return None
    return float(sub.iloc[0])


def _fmt(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.3f}"


def _write_report(out_dir: Path, metadata: dict[str, object], key_df: pd.DataFrame) -> None:
    mod_n = metadata["models"]["moderate_burden"]["n_study_ids"]
    high_n = metadata["models"]["high_burden"]["n_study_ids"]
    lines = [
        "# Trajectory Cluster Subgroup Hybrid Report",
        "",
        "## 1. 분석 목적",
        "- trajectory cluster별로 hybrid model을 따로 적합해 `GBP within` 효과가 burden 수준에 따라 달라지는지 확인했다.",
        "- 파워 문제를 고려해 `moderate_burden`과 `high_burden` 두 군집만 적합했다.",
        f"- moderate cluster n = `{mod_n}`, high cluster n = `{high_n}`",
        "",
        "## 2. 핵심 비교",
    ]
    for outcome in ["binary", "positive", "reinfection"]:
        lines.extend(
            [
                f"### {outcome}",
                f"- GBP within: moderate `{_fmt(_read_value(key_df, 'moderate_burden', outcome, 'gbp_lag1_within', 'effect'))}` (p={_fmt(_read_value(key_df, 'moderate_burden', outcome, 'gbp_lag1_within', 'p_value'))}) vs high `{_fmt(_read_value(key_df, 'high_burden', outcome, 'gbp_lag1_within', 'effect'))}` (p={_fmt(_read_value(key_df, 'high_burden', outcome, 'gbp_lag1_within', 'p_value'))})",
                f"- GBP between: moderate `{_fmt(_read_value(key_df, 'moderate_burden', outcome, 'gbp_lag1_between', 'effect'))}` (p={_fmt(_read_value(key_df, 'moderate_burden', outcome, 'gbp_lag1_between', 'p_value'))}) vs high `{_fmt(_read_value(key_df, 'high_burden', outcome, 'gbp_lag1_between', 'effect'))}` (p={_fmt(_read_value(key_df, 'high_burden', outcome, 'gbp_lag1_between', 'p_value'))})",
                f"- AMA1: moderate `{_fmt(_read_value(key_df, 'moderate_burden', outcome, 'AMA1R20_0', 'effect'))}` (p={_fmt(_read_value(key_df, 'moderate_burden', outcome, 'AMA1R20_0', 'p_value'))}) vs high `{_fmt(_read_value(key_df, 'high_burden', outcome, 'AMA1R20_0', 'effect'))}` (p={_fmt(_read_value(key_df, 'high_burden', outcome, 'AMA1R20_0', 'p_value'))})",
                f"- HCT between: moderate `{_fmt(_read_value(key_df, 'moderate_burden', outcome, 'HCT_cbc_locf_between', 'effect'))}` (p={_fmt(_read_value(key_df, 'moderate_burden', outcome, 'HCT_cbc_locf_between', 'p_value'))}) vs high `{_fmt(_read_value(key_df, 'high_burden', outcome, 'HCT_cbc_locf_between', 'effect'))}` (p={_fmt(_read_value(key_df, 'high_burden', outcome, 'HCT_cbc_locf_between', 'p_value'))})",
                "",
            ]
        )

    with (out_dir / "cluster_subgroup_report_ko.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trajectory cluster subgroup hybrid analyses.")
    parser.add_argument("--input", default=None, help="Input xlsx/csv path. Defaults to the merged 2026 dataset.")
    parser.add_argument("--output-dir", default=None, help="Directory where the subgroup outputs will be written.")
    parser.add_argument("--hct-mode", default="cbc_locf", choices=["baseline", "cbc_locf"], help="How to represent HCT over time.")
    parser.add_argument("--cluster-dir", default=None, help="Directory containing trajectory_cluster_membership.csv and trajectory_cluster_profiles.csv.")
    args = parser.parse_args()
    run(input_path=args.input, output_dir=args.output_dir, hct_mode=args.hct_mode, cluster_dir=args.cluster_dir)


if __name__ == "__main__":
    main()
