from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from top5_person_level.common import analysis_root, build_person_level_frame, ensure_output_dir


TERM_LABELS = {
    "HCT_0": "Baseline HCT",
    "mean_gbp": "Mean GBP130 antibody",
    "mean_garpa": "Mean GARP antibody",
    "mean_sea1a": "Mean SEA-1A antibody",
    "mean_rain_lag1": "Mean rain lag 1",
    "mean_temp_lag3": "Mean temp lag 3",
    "mean_ndvi_mean_lag1": "Mean NDVI lag 1",
    "mean_ndvi_mean": "Mean NDVI",
    "nightlight": "Nightlight",
    "Age_at_baseline": "Baseline age",
    "mean_wt": "Mean weight",
    "mean_ht": "Mean height",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}

CLUSTER_LABELS = {
    0: "Cluster 0",
    1: "Cluster 1",
    2: "Cluster 2",
    3: "Cluster 3",
    4: "Cluster 4",
}

MEDIATION_LABELS = {
    "mean_ndvi_to_mean_gbp_to_mean_ppf": "Mean NDVI -> Mean GBP -> Mean pPf",
    "mean_ndvi_to_mean_garpa_to_mean_ppf": "Mean NDVI -> Mean GARP -> Mean pPf",
    "hct0_to_mean_gbp_to_mean_ppf": "Baseline HCT -> Mean GBP -> Mean pPf",
    "mean_wt_to_mean_gbp_to_mean_ppf": "Mean weight -> Mean GBP -> Mean pPf",
}


def resolve_results_dir(bundle_dir: str | Path | None) -> Path:
    if bundle_dir is None:
        return analysis_root() / "analysis_outputs" / "top5_person_level_main"
    path = Path(bundle_dir)
    return path if path.is_absolute() else analysis_root() / path


def _term_label(term: str) -> str:
    return TERM_LABELS.get(term, term)


def _ci_from_coef(coef: pd.Series, se: pd.Series, exponentiate: bool = False) -> tuple[pd.Series, pd.Series]:
    lower = coef - 1.96 * se
    upper = coef + 1.96 * se
    if exponentiate:
        return np.exp(lower), np.exp(upper)
    return lower, upper


def _save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _fmt_pvalue(value: float) -> str:
    if pd.isna(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def _fmt_ratio(value: float) -> str:
    return f"{value:.2f}배"


def build_table1(bundle_dir: Path) -> pd.DataFrame:
    bin_df = pd.read_csv(bundle_dir / "01_burden_two_part" / "binary_part_coefficients.csv")
    pos_df = pd.read_csv(bundle_dir / "01_burden_two_part" / "positive_part_coefficients.csv")
    lag_df = pd.read_csv(bundle_dir / "02_lagged_climate_spatial" / "lagged_spatiotemporal_coefficients.csv")
    rec_df = pd.read_csv(bundle_dir / "03_reinfection_count" / "recurrent_event_hazard_ratios.csv")

    bin_keep = ["HCT_0", "mean_garpa", "nightlight", "mean_sea1a", "Age_at_baseline"]
    pos_keep = ["mean_gbp", "mean_rain_lag1", "mean_ndvi_mean_lag1", "HCT_0", "Age_at_baseline"]
    lag_keep = ["HCT_0", "mean_temp_lag3", "mean_rain_lag1", "mean_ndvi_mean_lag1", "nightlight"]
    rec_keep = ["mean_gbp", "HCT_0", "mean_garpa", "mean_wt", "mean_ht", "mean_rain_lag1"]

    bin_sub = bin_df.loc[bin_df["term"].isin(bin_keep)].copy()
    bin_sub["analysis"] = "1A. High infection burden odds"
    bin_sub["estimate_type"] = "OR"
    bin_sub["effect"] = bin_sub["exp_coef"]
    bin_sub["ci_low"], bin_sub["ci_high"] = _ci_from_coef(bin_sub["coef"], bin_sub["std_err"], exponentiate=True)
    bin_sub["outcome"] = "High infection burden"

    pos_sub = pos_df.loc[pos_df["term"].isin(pos_keep)].copy()
    pos_sub["analysis"] = "1B. Density among infected children"
    pos_sub["estimate_type"] = "Multiplier"
    pos_sub["effect"] = np.exp(pos_sub["coef"])
    pos_sub["ci_low"], pos_sub["ci_high"] = _ci_from_coef(pos_sub["coef"], pos_sub["std_err"], exponentiate=True)
    pos_sub["outcome"] = "log(1+mean positive pPf)"

    lag_sub = lag_df.loc[lag_df["term"].isin(lag_keep)].copy()
    lag_sub["analysis"] = "2. Climate-spatial burden"
    lag_sub["estimate_type"] = "Multiplier"
    lag_sub["effect"] = np.exp(lag_sub["coef"])
    lag_sub["ci_low"], lag_sub["ci_high"] = _ci_from_coef(lag_sub["coef"], lag_sub["std_err"], exponentiate=True)
    lag_sub["outcome"] = "log(1+mean pPf)"

    rec_sub = rec_df.loc[rec_df["term"].isin(rec_keep)].copy()
    rec_sub["analysis"] = "3. Reinfection count"
    rec_sub["estimate_type"] = "IRR"
    rec_sub["effect"] = rec_sub["exp_coef"]
    rec_sub["ci_low"], rec_sub["ci_high"] = _ci_from_coef(rec_sub["coef"], rec_sub["std_err"], exponentiate=True)
    rec_sub["outcome"] = "Reinfection count"

    combined = pd.concat(
        [
            bin_sub[["analysis", "outcome", "term", "estimate_type", "effect", "ci_low", "ci_high", "p_value"]],
            pos_sub[["analysis", "outcome", "term", "estimate_type", "effect", "ci_low", "ci_high", "p_value"]],
            lag_sub[["analysis", "outcome", "term", "estimate_type", "effect", "ci_low", "ci_high", "p_value"]],
            rec_sub[["analysis", "outcome", "term", "estimate_type", "effect", "ci_low", "ci_high", "p_value"]],
        ],
        ignore_index=True,
    )
    combined["predictor"] = combined["term"].map(_term_label)
    combined["direction"] = np.where(combined["effect"] > 1, "Higher burden", "Lower burden")
    combined = combined[["analysis", "outcome", "predictor", "estimate_type", "effect", "ci_low", "ci_high", "p_value", "direction"]]
    return combined.sort_values(["analysis", "p_value", "predictor"]).reset_index(drop=True)


def build_cluster_table(bundle_dir: Path) -> pd.DataFrame:
    cluster_profiles = pd.read_csv(bundle_dir / "04_trajectory_clustering" / "trajectory_cluster_profiles.csv")
    cluster_members = pd.read_csv(bundle_dir / "04_trajectory_clustering" / "trajectory_cluster_membership.csv")
    person = build_person_level_frame()
    merged = person.merge(cluster_members[["study_id", "trajectory_cluster"]], on="study_id", how="left")
    summary = (
        merged.groupby("trajectory_cluster")
        .agg(
            n_ids=("study_id", "nunique"),
            mean_pPf=("mean_pPf", "mean"),
            median_pPf=("median_pPf", "median"),
            infection_rate=("infection_rate", "mean"),
            mean_age=("Age_at_baseline", "mean"),
        )
        .reset_index()
    )
    hct_col = "mean_HCT_0" if "mean_HCT_0" in cluster_profiles.columns else "mean_hct"
    keep_cols = ["trajectory_cluster", hct_col, "mean_gbp", "mean_garpa", "mean_sea1a", "reinfection_count", "clearance_count", "slope_log_ppf"]
    table = summary.merge(cluster_profiles[keep_cols], on="trajectory_cluster", how="left")
    table["cluster_name"] = table["trajectory_cluster"].map(CLUSTER_LABELS).fillna(table["trajectory_cluster"].astype(str))
    table["infection_rate_pct"] = 100 * table["infection_rate"]
    table = table.rename(columns={hct_col: "mean_hct"})
    interpretation = {
        int(row["trajectory_cluster"]): (
            "Highest child-level burden profile." if row["mean_pPf"] == table["mean_pPf"].max() else "Lower child-level burden profile."
        )
        for _, row in table.iterrows()
    }
    table["interpretation"] = table["trajectory_cluster"].map(interpretation)
    return table.sort_values("trajectory_cluster").reset_index(drop=True)


def build_mediation_table(bundle_dir: Path) -> pd.DataFrame:
    med_df = pd.read_csv(bundle_dir / "05_mediation" / "mediation_summary.csv")
    med_df["pathway"] = med_df["label"].map(MEDIATION_LABELS).fillna(med_df["label"])
    med_df["ci_excludes_zero"] = np.where(
        (med_df["indirect_ci_low"] > 0) | (med_df["indirect_ci_high"] < 0),
        "Yes",
        "No",
    )
    med_df["interpretation"] = np.where(
        med_df["ci_excludes_zero"] == "Yes",
        "Indirect effect supported by bootstrap CI.",
        "Indirect effect is weak / uncertain because CI crosses 0.",
    )
    keep = [
        "pathway",
        "n_rows",
        "a_path",
        "b_path",
        "direct_effect",
        "indirect_effect",
        "indirect_ci_low",
        "indirect_ci_high",
        "total_effect",
        "median_prop_mediated",
        "ci_excludes_zero",
        "interpretation",
    ]
    return med_df[keep].sort_values("pathway").reset_index(drop=True)


def make_forest_plot(bundle_dir: Path, out_path: Path) -> None:
    table1 = build_table1(bundle_dir)
    selections = table1.loc[
        table1["predictor"].isin(
            [
                "Baseline HCT",
                "Mean GBP130 antibody",
                "Mean GARP antibody",
                "Mean rain lag 1",
                "Mean temp lag 3",
            ]
        )
    ].copy()
    selections = selections.sort_values(["analysis", "effect"])
    fig, ax = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    y = np.arange(len(selections))
    ax.errorbar(
        selections["effect"],
        y,
        xerr=[selections["effect"] - selections["ci_low"], selections["ci_high"] - selections["effect"]],
        fmt="o",
        color="#234f7d",
        ecolor="#234f7d",
        capsize=3,
    )
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(selections["analysis"] + " | " + selections["predictor"])
    ax.set_xlabel("Effect ratio")
    ax.set_title("Figure 1. Key person-level effects")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_lag_plot(bundle_dir: Path, out_path: Path) -> None:
    lag_df = pd.read_csv(bundle_dir / "02_lagged_climate_spatial" / "lag_effects_only.csv")
    keep = ["mean_rain_lag1", "mean_temp_lag3", "mean_ndvi_mean_lag1"]
    sub = lag_df.loc[lag_df["term"].isin(keep)].copy()
    sub["label"] = sub["term"].map(_term_label)
    sub["effect"] = np.exp(sub["coef"])
    sub["low"], sub["high"] = _ci_from_coef(sub["coef"], sub["std_err"], exponentiate=True)
    sub = sub.sort_values("effect")

    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    y = np.arange(len(sub))
    colors = np.where(sub["p_value"] < 0.05, "#b44d3a", "#9aa5b1")
    ax.barh(y, sub["effect"], color=colors)
    ax.errorbar(sub["effect"], y, xerr=[sub["effect"] - sub["low"], sub["high"] - sub["effect"]], fmt="none", ecolor="black", capsize=3)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"])
    ax.set_xlabel("Multiplier for log(1+mean pPf)")
    ax.set_title("Figure 2. Person-level lagged climate effects")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_cluster_plot(cluster_table: pd.DataFrame, out_path: Path) -> None:
    plot_df = cluster_table.copy().set_index("cluster_name", drop=False)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), constrained_layout=True, gridspec_kw={"height_ratios": [1.2, 2.3]})
    axes[0].bar(plot_df["cluster_name"], plot_df["n_ids"], color=["#6ba3d6", "#d9a85b", "#b44d3a"])
    axes[0].set_ylabel("Children")
    axes[0].set_title("Figure 3. Person-level trajectory clusters")

    heat_metrics = pd.DataFrame(
        {
            "Infection rate (%)": plot_df["infection_rate_pct"].to_numpy(),
            "Mean pPf": plot_df["mean_pPf"].to_numpy(),
            "Mean HCT": plot_df["mean_hct"].to_numpy(),
            "Mean GBP": plot_df["mean_gbp"].to_numpy(),
            "Mean GARP": plot_df["mean_garpa"].to_numpy(),
            "Reinfections": plot_df["reinfection_count"].to_numpy(),
        },
        index=plot_df["cluster_name"],
    )
    z = (heat_metrics - heat_metrics.mean()) / heat_metrics.std(ddof=0)
    im = axes[1].imshow(z.to_numpy(), cmap="RdYlBu_r", aspect="auto")
    axes[1].set_xticks(np.arange(len(heat_metrics.columns)))
    axes[1].set_xticklabels(heat_metrics.columns, rotation=20, ha="right")
    axes[1].set_yticks(np.arange(len(heat_metrics.index)))
    axes[1].set_yticklabels(heat_metrics.index)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            val = heat_metrics.iloc[i, j]
            axes[1].text(j, i, f"{val:.1f}" if val < 100 else f"{val:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Z-score")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_mediation_plot(med_table: pd.DataFrame, out_path: Path) -> None:
    plot_df = med_table.sort_values("indirect_effect").copy()
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    y = np.arange(len(plot_df))
    colors = np.where(plot_df["ci_excludes_zero"] == "Yes", "#b44d3a", "#4d7ea8")
    for idx, (_, row) in enumerate(plot_df.iterrows()):
        ax.errorbar(
            row["indirect_effect"],
            idx,
            xerr=[[row["indirect_effect"] - row["indirect_ci_low"]], [row["indirect_ci_high"] - row["indirect_effect"]]],
            fmt="o",
            color="black",
            ecolor=colors[idx],
            elinewidth=3,
            capsize=4,
        )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["pathway"])
    ax.set_xlabel("Indirect effect")
    ax.set_title("Figure 4. Person-level mediation indirect effects")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summaries(bundle_dir: Path, table1: pd.DataFrame, cluster_table: pd.DataFrame, med_table: pd.DataFrame, md_path: Path, ko_path: Path) -> None:
    with (bundle_dir / "01_burden_two_part" / "metadata.json").open("r", encoding="utf-8") as handle:
        burden_meta = json.load(handle)
    with (bundle_dir / "03_reinfection_count" / "metadata.json").open("r", encoding="utf-8") as handle:
        reinfection_meta = json.load(handle)
    with (bundle_dir / "04_trajectory_clustering" / "metadata.json").open("r", encoding="utf-8") as handle:
        cluster_meta = json.load(handle)
    with (bundle_dir / "05_mediation" / "metadata.json").open("r", encoding="utf-8") as handle:
        mediation_meta = json.load(handle)

    person = build_person_level_frame()
    lag_df = pd.read_csv(bundle_dir / "02_lagged_climate_spatial" / "lagged_spatiotemporal_coefficients.csv")
    rec_df = pd.read_csv(bundle_dir / "03_reinfection_count" / "recurrent_event_hazard_ratios.csv")
    k_diag = pd.read_csv(bundle_dir / "04_trajectory_clustering" / "k_selection_diagnostics.csv")

    hct_bin_row = table1.loc[(table1["analysis"] == "1A. High infection burden odds") & (table1["predictor"] == "Baseline HCT")].iloc[0]
    hct_pos_row = table1.loc[(table1["analysis"] == "1B. Density among infected children") & (table1["predictor"] == "Baseline HCT")].iloc[0]
    hct_rec_row = table1.loc[(table1["analysis"] == "3. Reinfection count") & (table1["predictor"] == "Baseline HCT")].iloc[0]
    gbp_pos_row = table1.loc[(table1["analysis"] == "1B. Density among infected children") & (table1["predictor"] == "Mean GBP130 antibody")].iloc[0]
    gbp_rec_row = table1.loc[(table1["analysis"] == "3. Reinfection count") & (table1["predictor"] == "Mean GBP130 antibody")].iloc[0]
    nightlight_bin_row = table1.loc[(table1["analysis"] == "1A. High infection burden odds") & (table1["predictor"] == "Nightlight")].iloc[0]
    garpa_bin_row = table1.loc[(table1["analysis"] == "1A. High infection burden odds") & (table1["predictor"] == "Mean GARP antibody")].iloc[0]
    sea1a_bin_row = table1.loc[(table1["analysis"] == "1A. High infection burden odds") & (table1["predictor"] == "Mean SEA-1A antibody")].iloc[0]
    rain_pos_row = table1.loc[(table1["analysis"] == "1B. Density among infected children") & (table1["predictor"] == "Mean rain lag 1")].iloc[0]
    strongest_lag = table1.loc[
        (table1["analysis"] == "2. Climate-spatial burden")
        & (table1["predictor"].isin(["Mean rain lag 1", "Mean temp lag 3", "Mean NDVI lag 1"]))
    ].sort_values("p_value").iloc[0]
    high_cluster = cluster_table.sort_values("mean_pPf", ascending=False).iloc[0]
    top_med = med_table.iloc[med_table["indirect_effect"].abs().idxmax()]
    supported_paths = med_table.loc[med_table["ci_excludes_zero"] == "Yes", "pathway"].tolist()

    lag_hct = lag_df.loc[lag_df["term"] == "HCT_0"].iloc[0]
    lag_rain = lag_df.loc[lag_df["term"] == "mean_rain_lag1"].iloc[0]
    lag_temp = lag_df.loc[lag_df["term"] == "mean_temp_lag3"].iloc[0]
    lag_ndvi = lag_df.loc[lag_df["term"] == "mean_ndvi_mean_lag1"].iloc[0]
    lag_gbp2 = lag_df.loc[lag_df["term"] == "mean_gbp_lag2"].iloc[0]
    lag_garpa2 = lag_df.loc[lag_df["term"] == "mean_garpa_lag2"].iloc[0]
    lag_risk2 = lag_df.loc[lag_df["term"] == "risk_area_on_village_2"].iloc[0]
    lag_risk3 = lag_df.loc[lag_df["term"] == "risk_area_on_village_3"].iloc[0]
    lag_kakola_ombaka = lag_df.loc[lag_df["term"] == "village_std_Kakola Ombaka"].iloc[0]
    lag_kakola_ahero = lag_df.loc[lag_df["term"] == "village_std_Kakola Ahero"].iloc[0]

    rec_garpa = rec_df.loc[rec_df["term"] == "mean_garpa"].iloc[0]
    rec_age = rec_df.loc[rec_df["term"] == "Age_at_baseline"].iloc[0]
    rec_lat = rec_df.loc[rec_df["term"] == "Latitude"].iloc[0]
    rec_lon = rec_df.loc[rec_df["term"] == "Longitude"].iloc[0]
    rec_kochogo_central = rec_df.loc[rec_df["term"] == "village_std_Kochogo Central"].iloc[0]
    rec_magina = rec_df.loc[rec_df["term"] == "village_std_Magina"].iloc[0]

    cluster0 = cluster_table.loc[cluster_table["trajectory_cluster"] == 0].iloc[0]
    cluster2 = cluster_table.loc[cluster_table["trajectory_cluster"] == 2].iloc[0]
    hct_mediation = med_table.loc[med_table["pathway"] == "Baseline HCT -> Mean GBP -> Mean pPf"].iloc[0]

    any_positive_n = int(person["any_positive"].sum())
    obs_median = float(person["obs_count"].median())
    high_infection_n = int(person["high_infection"].sum())
    high_infection_threshold_pct = 100 * float(burden_meta["high_infection_threshold_median_rate"])
    total_reinfections = int(reinfection_meta["total_reinfections"])
    cluster_silhouette = float(k_diag.loc[k_diag["k"] == int(cluster_meta["selected_k"]), "silhouette"].iloc[0])

    top_med_ci_text = (
        f"CI [{top_med['indirect_ci_low']:.6f}, {top_med['indirect_ci_high']:.6f}]"
        if top_med["ci_excludes_zero"] == "No"
        else f"CI [{top_med['indirect_ci_low']:.6f}, {top_med['indirect_ci_high']:.6f}] excludes 0"
    )

    md_lines = [
        "# Person-Level Top 5 Analysis Summary",
        "",
        "- Main frame: one child per row (n=400), with repeated visits summarized into child-level burden measures.",
        "- Analyses 1, 2, 3, and 5 were rebuilt as child-level models; analysis 4 remained trajectory clustering.",
        f"- Baseline HCT kept a protective direction for high burden odds ({hct_bin_row['effect']:.2f}x) and density among infected children ({hct_pos_row['effect']:.2f}x), but not for reinfection count ({hct_rec_row['effect']:.2f}x).",
        f"- Mean GBP130 tracked higher child-level parasite density ({gbp_pos_row['effect']:.2f}x) but near-null reinfection count ({gbp_rec_row['effect']:.2f}x).",
        f"- In the child-level lag model, Baseline HCT ({np.exp(lag_hct['coef']):.2f}x) and lagged antibody summaries remained more informative than the climate lags.",
        f"- Highest-burden cluster: {high_cluster['cluster_name']} with mean pPf {high_cluster['mean_pPf']:.0f}, infection rate {high_cluster['infection_rate_pct']:.1f}%, and mean HCT {high_cluster['mean_hct']:.1f}.",
        f"- Bootstrap-supported mediation pathway: {', '.join(supported_paths) if supported_paths else 'none'}; bootstrap draws={mediation_meta['bootstrap_draws']}.",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    ko_lines = [
        "# 아동 단위 1~5 재분석 상세 리포트",
        "",
        "## 1. 재분석 목적과 해석 원칙",
        "- 기존 1~5 중 1, 2, 3, 5번은 반복측정 행을 직접 사용하던 구조였고, 이번에는 이를 `아동 1명 = 1행`으로 다시 만들었다.",
        "- 따라서 이번 결과는 방문별 즉시효과가 아니라, `어떤 아동이 3년 동안 더 높은 burden을 보였는가`를 설명하는 child-level 결과로 읽어야 한다.",
        "- 4번 trajectory clustering은 원래부터 child-level 특징벡터를 기반으로 했기 때문에 유지했다.",
        "- 연속형 공변량은 표준화했기 때문에 OR, Multiplier, IRR는 대체로 `해당 변수 1 SD 증가`에 대한 변화량으로 해석할 수 있다.",
        "",
        "## 2. 데이터 구성과 person-level outcome 정의",
        f"- person-level frame은 총 `{len(person)}`명으로 구성했고, 아동당 관측횟수 중앙값은 `{obs_median:.0f}`회였다.",
        f"- 전체 `{any_positive_n}`명은 추적기간 중 한 번 이상 pPf 양성이었고, 양성 아동만 포함한 평균 밀도모형의 분석 표본은 `{burden_meta['positive_rows']}`명이었다.",
        f"- 높은 burden 여부는 `infection_rate`의 코호트 중앙값 `{high_infection_threshold_pct:.1f}%`를 넘는지로 정의했고, 이에 해당하는 아동은 `{high_infection_n}`명이었다.",
        f"- 재감염 count 모형은 총 `{total_reinfections}`건의 재감염 이벤트를 사용했고, 관측횟수 차이를 보정하기 위해 `log(obs_count)`를 offset으로 넣었다.",
        f"- mediation은 완전자료 `{int(med_table['n_rows'].iloc[0])}`명을 대상으로 `bootstrap {mediation_meta['bootstrap_draws']}회`를 사용했다.",
        "",
        "## 3. 분석 1: 아동 수준 burden two-part model",
        f"- 1A의 outcome은 높은 burden 여부였고, `Baseline HCT`는 OR {_fmt_ratio(hct_bin_row['effect'])}로 보호 방향이었지만 p={_fmt_pvalue(hct_bin_row['p_value'])}로 경계선 수준이었다. `Nightlight`도 OR {_fmt_ratio(nightlight_bin_row['effect'])}, p={_fmt_pvalue(nightlight_bin_row['p_value'])}로 유사한 방향이었다.",
        f"- 반대로 `Mean GARP antibody`는 OR {_fmt_ratio(garpa_bin_row['effect'])}, p={_fmt_pvalue(garpa_bin_row['p_value'])}, `Mean SEA-1A antibody`는 OR {_fmt_ratio(sea1a_bin_row['effect'])}, p={_fmt_pvalue(sea1a_bin_row['p_value'])}로 모두 burden 증가 방향이었다. child-level에서는 항체가 보호지표보다는 누적 노출량의 표지자처럼 읽힌다.",
        f"- 1B는 ever-positive 아동 `{burden_meta['positive_rows']}`명에서 `mean positive pPf`를 본 모형이었고, 가장 강한 변수는 `Mean GBP130 antibody`였다. 효과배수는 {_fmt_ratio(gbp_pos_row['effect'])}였고 p={_fmt_pvalue(gbp_pos_row['p_value'])}였다.",
        f"- 같은 1B에서 `Baseline HCT`는 {_fmt_ratio(hct_pos_row['effect'])}로 보호 방향을 유지했지만 p={_fmt_pvalue(hct_pos_row['p_value'])}로 불확실성이 남았다. `Mean rain lag 1`은 {_fmt_ratio(rain_pos_row['effect'])}, p={_fmt_pvalue(rain_pos_row['p_value'])}로 오히려 평균 밀도 감소 방향이었다.",
        "- 요약하면, child-level 두 부분 모형은 `HCT는 보호 방향`, `평균 항체는 고노출 표지자`라는 구조를 보여준다. 특히 GBP와 GARP는 방문 직전 보호효과보다 3년 누적 burden과 함께 움직이는 경향이 더 강하다.",
        "",
        "## 4. 분석 2: child-level lagged climate-spatial model",
        f"- 이 모형의 outcome은 `log(1 + mean pPf)`였고, 기후 lag 변수는 아동별 평균값으로 요약해 넣었다. 즉 visit-level lag effect가 아니라 `장기 환경 차이와 burden`의 관계를 보는 모델이다.",
        f"- `Baseline HCT`는 효과배수 {_fmt_ratio(np.exp(lag_hct['coef']))}, p={_fmt_pvalue(lag_hct['p_value'])}로 이번에도 보호 방향이었고, person-level에서 가장 일관된 혈액학 변수였다.",
        f"- 반면 순수 기후 변수들은 뚜렷하지 않았다. `Mean rain lag 1`은 {_fmt_ratio(np.exp(lag_rain['coef']))}, p={_fmt_pvalue(lag_rain['p_value'])}, `Mean temp lag 3`는 {_fmt_ratio(np.exp(lag_temp['coef']))}, p={_fmt_pvalue(lag_temp['p_value'])}, `Mean NDVI lag 1`은 {_fmt_ratio(np.exp(lag_ndvi['coef']))}, p={_fmt_pvalue(lag_ndvi['p_value'])}였다.",
        f"- 오히려 `Mean GBP lag 2`와 `Mean GARP lag 2`가 각각 {_fmt_ratio(np.exp(lag_gbp2['coef']))}, p={_fmt_pvalue(lag_gbp2['p_value'])}와 {_fmt_ratio(np.exp(lag_garpa2['coef']))}, p={_fmt_pvalue(lag_garpa2['p_value'])}로 burden 증가 방향이었다.",
        f"- 지역 변수도 강했다. `risk_area_on_village 2`와 `3`은 각각 약 {_fmt_ratio(np.exp(lag_risk2['coef']))}, {_fmt_ratio(np.exp(lag_risk3['coef']))}였고, `Kakola Ombaka`와 `Kakola Ahero`는 기준마을 대비 평균 burden이 높았다.",
        "- 따라서 child-level로 집계하면 단기 기후 lag 신호는 상당 부분 약해지고, 공간적 endemicity와 장기 누적 항체 수준이 더 큰 설명력을 갖는 그림으로 바뀐다.",
        "",
        "## 5. 분석 3: person-level reinfection count model",
        f"- 재감염 count 모형에서는 `Baseline HCT`가 IRR {_fmt_ratio(hct_rec_row['effect'])}, p={_fmt_pvalue(hct_rec_row['p_value'])}로 뚜렷한 보호 효과를 보이지 않았다. 이는 HCT가 전체 burden과 평균 밀도에는 관련되더라도, 재감염 횟수 자체를 줄이는 지표로는 약할 수 있음을 시사한다.",
        f"- 가장 일관된 증가 신호는 `Mean GARP antibody`였다. IRR은 {_fmt_ratio(np.exp(rec_garpa['coef']))}, p={_fmt_pvalue(rec_garpa['p_value'])}였고, GARP 역시 고노출 표지자일 가능성이 높다.",
        f"- `Baseline age`는 IRR {_fmt_ratio(np.exp(rec_age['coef']))}, p={_fmt_pvalue(rec_age['p_value'])}로 재감염 count 감소 방향이었고, 연령 증가에 따라 재감염 부담이 줄어드는 경향이 보였다.",
        f"- 공간 신호는 여전히 남아 있었다. `Latitude`와 `Longitude`는 각각 IRR {_fmt_ratio(np.exp(rec_lat['coef']))}, p={_fmt_pvalue(rec_lat['p_value'])}, IRR {_fmt_ratio(np.exp(rec_lon['coef']))}, p={_fmt_pvalue(rec_lon['p_value'])}였고, `Kochogo Central`과 `Magina`는 각각 IRR {_fmt_ratio(np.exp(rec_kochogo_central['coef']))}, p={_fmt_pvalue(rec_kochogo_central['p_value'])}, IRR {_fmt_ratio(np.exp(rec_magina['coef']))}, p={_fmt_pvalue(rec_magina['p_value'])}였다.",
        f"- `Mean GBP130 antibody`는 IRR {_fmt_ratio(gbp_rec_row['effect'])}, p={_fmt_pvalue(gbp_rec_row['p_value'])}로 거의 중립이었다. 따라서 child-level에선 GBP가 전체 밀도 burden에는 양의 방향이지만, 재감염 횟수 자체에는 거의 영향이 없는 것으로 정리된다.",
        "",
        "## 6. 분석 4: trajectory clustering",
        f"- 군집 수는 `k={cluster_meta['selected_k']}`가 선택됐고, silhouette는 `{cluster_silhouette:.3f}`였다. 상대적으로는 k=3이 최선이지만 절대값이 높지는 않아서, 군집은 `고정된 생물학적 subtype`보다 `해석을 돕는 패턴 분류`로 보는 것이 적절하다.",
        f"- `Cluster 1`은 `{int(high_cluster['n_ids'])}`명으로 구성된 최상위 burden 군이었다. 평균 pPf는 `{high_cluster['mean_pPf']:.0f}`, 감염률은 `{high_cluster['infection_rate_pct']:.1f}%`, 평균 HCT는 `{high_cluster['mean_hct']:.1f}`, 평균 GBP는 `{high_cluster['mean_gbp']:.0f}`, 평균 GARP는 `{high_cluster['mean_garpa']:.0f}`였다.",
        f"- `Cluster 0`은 `{int(cluster0['n_ids'])}`명으로 가장 작은 군이었고, 감염률은 `{cluster0['infection_rate_pct']:.1f}%`로 매우 낮았다. 그런데 평균 pPf는 `{cluster0['mean_pPf']:.0f}`로 상대적으로 높았기 때문에, `평소엔 거의 음성이지만 걸릴 때는 강하게 튀는 군`으로 해석할 여지가 있다.",
        f"- `Cluster 2`는 `{int(cluster2['n_ids'])}`명으로 가장 큰 군이었고, 감염률 `{cluster2['infection_rate_pct']:.1f}%`, 평균 pPf `{cluster2['mean_pPf']:.0f}`, 재감염 평균 `{cluster2['reinfection_count']:.2f}`였다. 즉 중간 burden이지만 clear-reinfect cycle이 반복되는 군으로 읽힌다.",
        "- 따라서 군집 결과는 적어도 세 종류의 burden pattern이 존재함을 시사한다. `지속 고부담군`, `낮은 빈도-고강도군`, `중간 burden의 반복순환군`이라는 구분은 보고서와 그림 설명에 유용하다.",
        "",
        "## 7. 분석 5: person-level mediation",
        f"- 총 4개 경로 중 bootstrap CI가 0을 넘지 않은 경로는 `{', '.join(supported_paths) if supported_paths else '없음'}`뿐이었다.",
        f"- 가장 강한 경로는 `{top_med['pathway']}`였고 간접효과는 `{top_med['indirect_effect']:.4f}`, 95% bootstrap CI는 `[{top_med['indirect_ci_low']:.4f}, {top_med['indirect_ci_high']:.4f}]`였다.",
        f"- 다만 이 경로는 direct effect `{top_med['direct_effect']:.4f}`와 indirect effect `{top_med['indirect_effect']:.4f}`의 부호가 반대였다. 즉 `inconsistent mediation` 또는 `suppression` 구조라서, 단순한 직선형 인과경로로 쓰기엔 조심해야 한다.",
        f"- `Baseline HCT -> Mean GBP -> Mean pPf` 경로는 간접효과 `{hct_mediation['indirect_effect']:.4f}`였지만 CI가 0을 포함했다. 따라서 HCT의 보호 효과를 GBP 매개로 설명하는 근거는 현재 자료에선 약하다.",
        "",
        "## 8. 통합 해석",
        f"- person-level로 바꾼 뒤에도 `Baseline HCT`는 높은 burden odds와 평균 밀도에 대해 일관되게 보호 방향이었다. 근거는 OR {_fmt_ratio(hct_bin_row['effect'])}, Multiplier {_fmt_ratio(hct_pos_row['effect'])}이며, 재감염 count에서는 같은 패턴이 재현되지 않았다.",
        "- 항체는 child-level에서 더 분명하게 `고노출 표지자`처럼 보였다. 특히 GBP와 GARP는 방문 직전 보호효과라기보다, 3년 평균 burden이 큰 아이에서 함께 높아지는 방향으로 읽힌다.",
        f"- 기후 lag 신호는 person-level 집계 후 약해졌고, 이번 모델에서 가장 강한 순수 기후 항은 `{strongest_lag['predictor']}`였지만 효과배수 {_fmt_ratio(strongest_lag['effect'])}, p={_fmt_pvalue(strongest_lag['p_value'])}로 명확하지 않았다.",
        "- trajectory clustering은 단일 평균효과만으로는 보이지 않는 이질성을 보여준다. 특히 `Cluster 1`은 명확한 고부담군이고, `Cluster 0`은 저빈도-고강도 패턴을 시사한다.",
        "",
        "## 9. 한계와 보고 시 주의점",
        "- 일부 모형에서 village, risk area, 좌표 변수가 겹치면서 설계행렬이 거의 특이해졌고, 몇몇 범주계수는 표준오차가 계산되지 않거나 매우 불안정했다.",
        "- 따라서 village, risk area, 좌표 관련 계수는 방향성 참고용으로 두고, 과도하게 정밀한 추정치처럼 쓰지 않는 것이 좋다.",
        f"- mediation bootstrap은 `{mediation_meta['bootstrap_draws']}`회로 아직 적은 편이다. 최종 원고용이면 500회 이상으로 늘리는 것이 안전하다.",
        "- person-level 집계는 leakage 우려를 줄이고 해석을 단순화하는 장점이 있지만, 방문별 선후관계를 희생한다. 따라서 `1개월 지연효과` 같은 문장은 본문에서 강하게 쓰기보다 `장기 burden correlate`로 표현하는 편이 맞다.",
        "- 이번 person-level 버전의 HCT는 `Baseline HCT`를 사용했기 때문에, 시간변화하는 빈혈 상태 자체를 반영한 것은 아니다. 방문별 CBC HCT를 사용한 time-varying sensitivity analysis는 별도 보조분석으로 유지하는 것이 적절하다.",
        "",
        "## 10. 현재 데이터에서 가장 안전한 결론",
        f"- 첫째, baseline HCT가 높은 아동일수록 3년 전체 burden이 낮은 경향은 유지된다. 근거는 burden odds {_fmt_ratio(hct_bin_row['effect'])}, 평균 밀도 {_fmt_ratio(hct_pos_row['effect'])}이며, 재감염 count에서는 일관되지 않았다.",
        "- 둘째, 평균 GBP와 GARP가 높은 아동은 대체로 더 높은 burden을 가진다. 이는 보호항체라기보다 누적 노출량 또는 transmission intensity의 표지자로 해석하는 편이 현재 결과와 더 잘 맞는다.",
        "- 셋째, child-level burden 차이는 단기 기후 lag보다 지역성과 누적 노출 구조에 더 크게 좌우된다.",
        f"- 넷째, `Cluster 1`은 감염률 `{high_cluster['infection_rate_pct']:.1f}%`, 평균 pPf `{high_cluster['mean_pPf']:.0f}`의 명확한 고부담 하위군이므로, 발표나 보고서에서 별도 하위군으로 강조할 가치가 있다.",
        f"- 다섯째, mediation은 `{', '.join(supported_paths) if supported_paths else '지지되는 경로 없음'}` 정도의 신호만 보였고, 아직은 기전 확정 근거라기보다 서사를 보조하는 수준으로 두는 것이 적절하다.",
    ]
    ko_path.write_text("\n".join(ko_lines), encoding="utf-8")


def run(bundle_dir: str | Path | None = None, output_dir: str | Path | None = None) -> Path:
    bundle_path = resolve_results_dir(bundle_dir)
    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "top5_person_level_report")

    table1 = build_table1(bundle_path)
    cluster_table = build_cluster_table(bundle_path)
    med_table = build_mediation_table(bundle_path)

    _save_csv(table1, out_dir / "table1_model_findings.csv")
    _save_csv(cluster_table, out_dir / "table2_trajectory_clusters.csv")
    _save_csv(med_table, out_dir / "table3_mediation_summary.csv")

    make_forest_plot(bundle_path, out_dir / "fig1_forest_main_effects.png")
    make_lag_plot(bundle_path, out_dir / "fig2_lagged_effects.png")
    make_cluster_plot(cluster_table, out_dir / "fig3_trajectory_clusters.png")
    make_mediation_plot(med_table, out_dir / "fig4_mediation_effects.png")
    write_summaries(bundle_path, table1, cluster_table, med_table, out_dir / "report_summary.md", out_dir / "report_summary_ko.md")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Create summary tables and figures for person-level analyses 1-5.")
    parser.add_argument("--bundle-dir", default=None, help="Directory containing person-level analysis outputs.")
    parser.add_argument("--output-dir", default=None, help="Directory where report outputs will be written.")
    args = parser.parse_args()
    out_dir = run(bundle_dir=args.bundle_dir, output_dir=args.output_dir)
    print(out_dir)


if __name__ == "__main__":
    main()
