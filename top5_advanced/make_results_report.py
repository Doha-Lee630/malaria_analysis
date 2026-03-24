from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from top5_advanced.common import HCT_COLUMN_LABELS, analysis_root, ensure_output_dir, load_analysis_frame


HCT_LABELS_KO = {
    "HCT_0": "기준 HCT",
    "HCT_cbc_locf": "방문 갱신 HCT (CBC LOCF)",
}

TERM_LABELS = {
    **HCT_COLUMN_LABELS,
    "gbp": "GBP130 antibody",
    "garpa": "GARP antibody",
    "sea1a": "SEA-1A antibody",
    "rain_lag1": "Rain lag 1",
    "rain_lag2": "Rain lag 2",
    "rain_lag3": "Rain lag 3",
    "temp_lag1": "Temp lag 1",
    "temp_lag3": "Temp lag 3",
    "ndvi_mean_lag1": "NDVI lag 1",
    "ndvi_mean_lag2": "NDVI lag 2",
    "nightlight": "Nightlight",
    "ageM": "Age (months)",
    "ht": "Height",
    "wt": "Weight",
    "pPf_lag1": "Prior pPf",
    "season_cos12": "Season cosine",
    "season_sin12": "Season sine",
    "year_2019": "Year 2019",
    "year_2020": "Year 2020",
    "year_2021": "Year 2021",
    "village_std_Kochogo Central": "Village: Kochogo Central",
    "village_std_Magina": "Village: Magina",
    "village_std_Nyakongo": "Village: Nyakongo",
    "village_std_Kakola Ombaka": "Village: Kakola Ombaka",
}

CLUSTER_NAME_MAP = {
    0: "Cluster 0: Stable-moderate",
    1: "Cluster 1: Delayed-risk",
    2: "Cluster 2: High-burden",
}

MEDIATION_LABELS = {
    "ndvi_to_gbp_to_ppf": "NDVI -> GBP -> pPf",
    "ndvi_to_garpa_to_ppf": "NDVI -> GARP -> pPf",
    "hct0_to_gbp_to_ppf": "Baseline HCT -> GBP -> pPf",
    "hct_visit_to_gbp_to_ppf": "Visit-updated HCT -> GBP -> pPf",
    "wt_to_gbp_to_ppf": "Weight -> GBP -> pPf",
}


def resolve_results_dir(bundle_dir: str | Path | None) -> Path:
    if bundle_dir is None:
        return analysis_root() / "analysis_outputs" / "top5_bundle_finalcheck"
    path = Path(bundle_dir)
    return path if path.is_absolute() else analysis_root() / path


def resolve_mediation_dir(bundle_dir: Path, mediation_dir: str | Path | None) -> Path:
    if mediation_dir is not None:
        path = Path(mediation_dir)
        return path if path.is_absolute() else analysis_root() / path

    bundle_default = bundle_dir / "05_mediation"
    if (bundle_default / "mediation_summary.csv").exists():
        return bundle_default

    preferred = analysis_root() / "analysis_outputs" / "top5_report_source" / "05_mediation_boot300"
    if (preferred / "mediation_summary.csv").exists():
        return preferred
    return bundle_default


def infer_hct_term(bundle_dir: Path) -> str:
    metadata_path = bundle_dir / "01_hurdle_gee" / "metadata.json"
    if metadata_path.exists():
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        candidate = payload.get("hct_covariate")
        if candidate in HCT_COLUMN_LABELS:
            return candidate

    candidates = list(HCT_COLUMN_LABELS)
    for path, key in [
        (bundle_dir / "01_hurdle_gee" / "binary_part_coefficients.csv", "term"),
        (bundle_dir / "01_hurdle_gee" / "positive_part_coefficients.csv", "term"),
        (bundle_dir / "02_lagged_spatiotemporal" / "lagged_spatiotemporal_coefficients.csv", "term"),
        (bundle_dir / "03_recurrent_event" / "recurrent_event_hazard_ratios.csv", "covariate"),
    ]:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if key in df.columns:
            for candidate in candidates:
                if candidate in set(df[key].dropna().astype(str)):
                    return candidate

    return "HCT_0"


def infer_cluster_hct_column(cluster_profiles: pd.DataFrame, hct_term: str) -> str:
    preferred = f"mean_{hct_term}"
    if preferred in cluster_profiles.columns:
        return preferred

    for candidate in [f"mean_{term}" for term in HCT_COLUMN_LABELS]:
        if candidate in cluster_profiles.columns:
            return candidate

    raise ValueError("No HCT summary column was found in trajectory_cluster_profiles.csv")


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


def build_table1(bundle_dir: Path) -> pd.DataFrame:
    hct_term = infer_hct_term(bundle_dir)
    bin_df = pd.read_csv(bundle_dir / "01_hurdle_gee" / "binary_part_coefficients.csv")
    pos_df = pd.read_csv(bundle_dir / "01_hurdle_gee" / "positive_part_coefficients.csv")
    lag_df = pd.read_csv(bundle_dir / "02_lagged_spatiotemporal" / "lagged_spatiotemporal_coefficients.csv")
    rec_df = pd.read_csv(bundle_dir / "03_recurrent_event" / "recurrent_event_hazard_ratios.csv")

    bin_keep = [hct_term, "garpa", "nightlight", "sea1a", "season_cos12", "year_2021"]
    pos_keep = ["gbp", "rain_lag1", "ndvi_mean_lag1", hct_term, "ageM", "year_2019"]
    lag_keep = [hct_term, "temp_lag3", "rain_lag1", "rain_lag2", "rain_lag3", "nightlight"]
    rec_keep = ["gbp", hct_term, "garpa", "wt", "ht", "rain_lag1"]

    bin_sub = bin_df.loc[bin_df["term"].isin(bin_keep)].copy()
    bin_sub["analysis"] = "1A. Infection odds"
    bin_sub["estimate_type"] = "OR"
    bin_sub["effect"] = bin_sub["exp_coef"]
    lower, upper = _ci_from_coef(bin_sub["coef"], bin_sub["std_err"], exponentiate=True)
    bin_sub["ci_low"] = lower
    bin_sub["ci_high"] = upper
    bin_sub["outcome"] = "pPf > 0"

    pos_sub = pos_df.loc[pos_df["term"].isin(pos_keep)].copy()
    pos_sub["analysis"] = "1B. Density among positives"
    pos_sub["estimate_type"] = "Multiplier"
    pos_sub["effect"] = np.exp(pos_sub["coef"])
    lower, upper = _ci_from_coef(pos_sub["coef"], pos_sub["std_err"], exponentiate=True)
    pos_sub["ci_low"] = lower
    pos_sub["ci_high"] = upper
    pos_sub["outcome"] = "log(1+pPf) | pPf > 0"

    lag_sub = lag_df.loc[lag_df["term"].isin(lag_keep)].copy()
    lag_sub["analysis"] = "2. Lagged spatiotemporal"
    lag_sub["estimate_type"] = "Multiplier"
    lag_sub["effect"] = np.exp(lag_sub["coef"])
    lower, upper = _ci_from_coef(lag_sub["coef"], lag_sub["std_err"], exponentiate=True)
    lag_sub["ci_low"] = lower
    lag_sub["ci_high"] = upper
    lag_sub["outcome"] = "log(1+pPf)"

    rec_sub = rec_df.loc[rec_df["covariate"].isin(rec_keep)].copy()
    rec_sub["analysis"] = "3. Recurrent-event"
    rec_sub["term"] = rec_sub["covariate"]
    rec_sub["estimate_type"] = "HR"
    rec_sub["effect"] = rec_sub["hazard_ratio"]
    rec_sub["ci_low"] = rec_sub["exp(coef) lower 95%"]
    rec_sub["ci_high"] = rec_sub["exp(coef) upper 95%"]
    rec_sub["p_value"] = rec_sub["p"]
    rec_sub["outcome"] = "Reinfection hazard"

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
    combined["direction"] = np.where(combined["effect"] > 1, "Higher risk / density", "Lower risk / density")
    combined = combined[["analysis", "outcome", "predictor", "estimate_type", "effect", "ci_low", "ci_high", "p_value", "direction"]]
    combined = combined.sort_values(["analysis", "p_value", "predictor"]).reset_index(drop=True)
    return combined


def build_cluster_table(bundle_dir: Path) -> pd.DataFrame:
    hct_term = infer_hct_term(bundle_dir)
    cluster_profiles = pd.read_csv(bundle_dir / "04_trajectory_clustering" / "trajectory_cluster_profiles.csv")
    cluster_members = pd.read_csv(bundle_dir / "04_trajectory_clustering" / "trajectory_cluster_membership.csv")
    raw_df = load_analysis_frame()

    merged = raw_df.merge(cluster_members[["study_id", "trajectory_cluster"]], on="study_id", how="left")
    raw_summary = (
        merged.groupby("trajectory_cluster")
        .agg(
            n_ids=("study_id", "nunique"),
            n_rows=("study_id", "size"),
            mean_pPf=("pPf", "mean"),
            median_pPf=("pPf", "median"),
            prevalence=("ppf_positive", "mean"),
            mean_ageM=("ageM", "mean"),
        )
        .reset_index()
    )

    hct_profile_col = infer_cluster_hct_column(cluster_profiles, hct_term)
    keep_cols = ["trajectory_cluster", hct_profile_col, "mean_gbp", "mean_garpa", "mean_sea1a", "reinfection_count", "clearance_count", "slope_log_ppf"]
    cluster_table = raw_summary.merge(cluster_profiles[keep_cols], on="trajectory_cluster", how="left")
    cluster_table["cluster_name"] = cluster_table["trajectory_cluster"].map(CLUSTER_NAME_MAP)
    cluster_table["prevalence_pct"] = 100 * cluster_table["prevalence"]
    cluster_table["hct_measure"] = HCT_COLUMN_LABELS.get(hct_term, hct_term)
    cluster_table = cluster_table.rename(columns={hct_profile_col: "mean_hct"})
    cluster_table = cluster_table[
        [
            "trajectory_cluster",
            "cluster_name",
            "n_ids",
            "mean_pPf",
            "median_pPf",
            "prevalence_pct",
            "mean_hct",
            "mean_gbp",
            "mean_garpa",
            "mean_sea1a",
            "reinfection_count",
            "clearance_count",
            "slope_log_ppf",
            "mean_ageM",
            "hct_measure",
        ]
    ].sort_values("trajectory_cluster")

    interpretation = {
        0: "Most children; moderate burden with relatively stable trajectory.",
        1: "Mostly parasite-negative but upward trajectory when infection emerges.",
        2: f"Persistently high-burden subgroup with high antibody levels and lower {HCT_COLUMN_LABELS.get(hct_term, hct_term).lower()}.",
    }
    cluster_table["interpretation"] = cluster_table["trajectory_cluster"].map(interpretation)
    return cluster_table


def build_mediation_table(mediation_dir: Path) -> pd.DataFrame:
    med_df = pd.read_csv(mediation_dir / "mediation_summary.csv")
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
    med_df = med_df[
        [
            "pathway",
            "n_rows",
            "n_study_ids",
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
    ].sort_values("pathway")
    return med_df


def make_forest_plot(bundle_dir: Path, out_path: Path) -> None:
    hct_term = infer_hct_term(bundle_dir)
    bin_df = pd.read_csv(bundle_dir / "01_hurdle_gee" / "binary_part_coefficients.csv")
    pos_df = pd.read_csv(bundle_dir / "01_hurdle_gee" / "positive_part_coefficients.csv")
    rec_df = pd.read_csv(bundle_dir / "03_recurrent_event" / "recurrent_event_hazard_ratios.csv")

    selections = [
        ("Infection odds", bin_df, [hct_term, "garpa", "nightlight", "season_cos12"], "term", "exp_coef", "coef", "std_err"),
        ("Density among positives", pos_df, ["gbp", "rain_lag1", "ndvi_mean_lag1", hct_term], "term", None, "coef", "std_err"),
        ("Reinfection hazard", rec_df, ["gbp", hct_term, "garpa", "wt"], "covariate", "hazard_ratio", None, None),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.5), constrained_layout=True)

    for ax, (title, df, keep, key_col, effect_col, coef_col, se_col) in zip(axes, selections):
        sub = df.loc[df[key_col].isin(keep)].copy()
        sub["label"] = sub[key_col].map(_term_label)
        if effect_col is None:
            sub["effect"] = np.exp(sub[coef_col])
            low, high = _ci_from_coef(sub[coef_col], sub[se_col], exponentiate=True)
            sub["low"] = low
            sub["high"] = high
        elif title == "Reinfection hazard":
            sub["effect"] = sub["hazard_ratio"]
            sub["low"] = sub["exp(coef) lower 95%"]
            sub["high"] = sub["exp(coef) upper 95%"]
        else:
            sub["effect"] = sub[effect_col]
            low, high = _ci_from_coef(sub[coef_col], sub[se_col], exponentiate=True)
            sub["low"] = low
            sub["high"] = high

        sub = sub.sort_values("effect")
        y = np.arange(len(sub))
        ax.errorbar(
            sub["effect"],
            y,
            xerr=[sub["effect"] - sub["low"], sub["high"] - sub["effect"]],
            fmt="o",
            color="#234f7d",
            ecolor="#234f7d",
            capsize=3,
        )
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["label"])
        ax.set_title(title)
        ax.set_xlabel("Effect ratio")

    fig.suptitle("Figure 1. Key effect sizes across analyses 1 and 3", fontsize=13)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_lag_plot(bundle_dir: Path, out_path: Path) -> None:
    lag_df = pd.read_csv(bundle_dir / "02_lagged_spatiotemporal" / "lag_effects_only.csv")
    keep = ["rain_lag1", "rain_lag2", "rain_lag3", "temp_lag1", "temp_lag3", "gbp_lag2", "garpa_lag2"]
    sub = lag_df.loc[lag_df["term"].isin(keep)].copy()
    sub["label"] = sub["term"].map(_term_label)
    sub["multiplier"] = np.exp(sub["coef"])
    low, high = _ci_from_coef(sub["coef"], sub["std_err"], exponentiate=True)
    sub["low"] = low
    sub["high"] = high
    sub = sub.sort_values("multiplier")

    colors = np.where(sub["p_value"] < 0.05, "#b44d3a", "#9aa5b1")

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    y = np.arange(len(sub))
    ax.barh(y, sub["multiplier"], color=colors)
    ax.errorbar(
        sub["multiplier"],
        y,
        xerr=[sub["multiplier"] - sub["low"], sub["high"] - sub["multiplier"]],
        fmt="none",
        ecolor="black",
        capsize=3,
        linewidth=1,
    )
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"])
    ax.set_xlabel("Multiplier for log(1+pPf)")
    ax.set_title("Figure 2. Lagged climate and antibody effects")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_cluster_plot(cluster_table: pd.DataFrame, out_path: Path) -> None:
    plot_df = cluster_table.copy()
    plot_df["cluster_name"] = plot_df["cluster_name"].fillna(plot_df["trajectory_cluster"].astype(str))
    plot_df = plot_df.set_index("cluster_name", drop=False)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), constrained_layout=True, gridspec_kw={"height_ratios": [1.2, 2.3]})

    axes[0].bar(plot_df["cluster_name"], plot_df["n_ids"], color=["#6ba3d6", "#d9a85b", "#b44d3a"])
    axes[0].set_ylabel("Children")
    axes[0].set_title("Figure 3. Trajectory clusters")

    heat_metrics = pd.DataFrame(
        {
            "Prevalence (%)": plot_df["prevalence_pct"].to_numpy(),
            "Mean pPf": plot_df["mean_pPf"].to_numpy(),
            plot_df["hct_measure"].iloc[0]: plot_df["mean_hct"].to_numpy(),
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
            value = heat_metrics.iloc[i, j]
            text = f"{value:.1f}" if value < 100 else f"{value:.0f}"
            axes[1].text(j, i, text, ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Z-score")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_mediation_plot(med_table: pd.DataFrame, out_path: Path) -> None:
    plot_df = med_table.copy().sort_values("indirect_effect")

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
    ax.set_title("Figure 4. Mediation indirect effects with bootstrap CI")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_markdown_summary(bundle_dir: Path, mediation_dir: Path, table1: pd.DataFrame, cluster_table: pd.DataFrame, med_table: pd.DataFrame, out_path: Path) -> None:
    hct_term = infer_hct_term(bundle_dir)
    hct_label = HCT_COLUMN_LABELS.get(hct_term, hct_term)
    top_bin = table1.loc[table1["analysis"] == "1A. Infection odds"].sort_values("p_value").head(3)
    lag_only = table1.loc[
        (table1["analysis"] == "2. Lagged spatiotemporal")
        & (table1["predictor"].str.contains("lag", case=False))
    ].sort_values("p_value")
    top_lag = lag_only.head(4)
    bin_all = table1.loc[table1["analysis"] == "1A. Infection odds"]
    pos_all = table1.loc[table1["analysis"] == "1B. Density among positives"]
    rec_all = table1.loc[table1["analysis"] == "3. Recurrent-event"]
    cluster2 = cluster_table.sort_values("mean_pPf", ascending=False).iloc[0]
    hct_or = bin_all.loc[bin_all["predictor"] == hct_label, "effect"].iloc[0]
    hct_density = pos_all.loc[pos_all["predictor"] == hct_label, "effect"].iloc[0]
    hct_hr = rec_all.loc[rec_all["predictor"] == hct_label, "effect"].iloc[0]
    gbp_density = pos_all.loc[pos_all["predictor"] == "GBP130 antibody", "effect"].iloc[0]
    gbp_hr = rec_all.loc[rec_all["predictor"] == "GBP130 antibody", "effect"].iloc[0]
    largest_med = med_table.loc[med_table["indirect_effect"].abs().idxmax(), "pathway"]

    lines = [
        "# Top 5 Advanced Analysis Summary",
        "",
        "## Data scope",
        f"- Analyses 1-4 use the revised bundle in `{bundle_dir}`.",
        f"- Mediation uses `{mediation_dir}` for a higher-bootstrap estimate.",
        "- Repeated-measures structure: 400 children, 31 visits, 12,400 rows total.",
        "- Method revision: `HCT_M36` was removed because it is an end-of-study value replicated across earlier visits.",
        f"- Hematology mode in this bundle: `{hct_term}` ({hct_label}).",
        "",
        "## Table guide",
        "- `table1_model_findings.csv`: key coefficients from hurdle, lagged, and recurrent-event models.",
        "- `table2_trajectory_clusters.csv`: phenotype summary for the 3 longitudinal clusters.",
        "- `table3_mediation_summary.csv`: direct and indirect effects for the mediation pathways.",
        "",
        "## Main interpretation",
        f"- {hct_label} was the main hematologic signal across models. Infection odds fell to {hct_or:.2f}x, density among positives fell to {hct_density:.2f}x, and reinfection hazard fell to {hct_hr:.2f}x.",
        f"- Rainfall and temperature showed delayed effects rather than same-month effects. The strongest lag signal was {top_lag.iloc[0]['predictor']} with a {top_lag.iloc[0]['effect']:.2f}x multiplier.",
        f"- GBP130 behaved as a mixed marker: among infected children it was associated with lower density ({gbp_density:.2f}x), but reinfection hazard was higher ({gbp_hr:.2f}x), suggesting partial protection plus high-exposure marking.",
        f"- The highest-burden subgroup was {cluster2['cluster_name']} with mean pPf {cluster2['mean_pPf']:.0f}, prevalence {cluster2['prevalence_pct']:.1f}%, and mean {cluster2['hct_measure']} {cluster2['mean_hct']:.1f}.",
        f"- Mediation effects were small. The largest indirect pathway was {largest_med}, but bootstrap CIs should be checked directly before claiming a confirmed mediated effect.",
        "- Any row-level machine-learning screening should be treated as exploratory unless folds are grouped by `StudyID`; standard 5-fold CV at the row level can leak repeated observations across train/test splits.",
        "",
        "## Figure guide",
        "- `fig1_forest_main_effects.png`: key effect ratios from analyses 1 and 3.",
        "- `fig2_lagged_effects.png`: lagged climate and antibody effects from analysis 2.",
        "- `fig3_trajectory_clusters.png`: cluster sizes plus phenotype heatmap from analysis 4.",
        "- `fig4_mediation_effects.png`: indirect mediation effects and bootstrap confidence intervals.",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_korean_summary(bundle_dir: Path, mediation_dir: Path, table1: pd.DataFrame, cluster_table: pd.DataFrame, med_table: pd.DataFrame, out_path: Path) -> None:
    hct_term = infer_hct_term(bundle_dir)
    hct_label = HCT_COLUMN_LABELS.get(hct_term, hct_term)
    hct_label_ko = HCT_LABELS_KO.get(hct_term, hct_term)
    bin_all = table1.loc[table1["analysis"] == "1A. Infection odds"]
    pos_all = table1.loc[table1["analysis"] == "1B. Density among positives"]
    lag_all = table1.loc[table1["analysis"] == "2. Lagged spatiotemporal"]
    rec_all = table1.loc[table1["analysis"] == "3. Recurrent-event"]
    cluster2 = cluster_table.sort_values("mean_pPf", ascending=False).iloc[0]

    baseline_hct_or = bin_all.loc[bin_all["predictor"] == hct_label, "effect"].iloc[0]
    baseline_hct_density = pos_all.loc[pos_all["predictor"] == hct_label, "effect"].iloc[0]
    baseline_hct_hr = rec_all.loc[rec_all["predictor"] == hct_label, "effect"].iloc[0]
    gbp_density = pos_all.loc[pos_all["predictor"] == "GBP130 antibody", "effect"].iloc[0]
    gbp_hr = rec_all.loc[rec_all["predictor"] == "GBP130 antibody", "effect"].iloc[0]
    lag_only = lag_all.loc[lag_all["predictor"].str.contains("lag", case=False)].sort_values("p_value")
    strongest_lag = lag_only.iloc[0]
    med_top = med_table.loc[med_table["indirect_effect"].abs().idxmax()]

    lines = [
        "# 말라리아 반복추적자료 고급분석 수정 리포트",
        "",
        "## 1. 이번 수정의 핵심",
        f"- 본 리포트는 `{bundle_dir}`와 `{mediation_dir}`를 기준으로 재작성했다.",
        "- 기존 버전에서 사용했던 `HCT_M36`는 연구 종료 시점 값이 이전 방문행에 반복 입력된 변수이므로, 시간 순서를 뒤집는 후향 정보로 판단했다.",
        f"- 이번 번들의 혈액학 표현은 `{hct_term}`이며, 해석 라벨은 `{hct_label}`로 통일했다.",
        "- `CBCe_HCT_M`는 일부 방문에서만 관측되므로, 민감도 분석에서는 관측 이후만 앞으로 전달하는 LOCF 규칙을 사용하고 미래값을 과거로 채우지 않았다.",
        "",
        "## 2. 데이터 구조와 해석 원칙",
        "- 전체 자료는 400명, 12,400행, 약 31회 반복추적 구조다.",
        "- 반복측정 자료이므로 GEE와 time-varying survival 모델은 `StudyID` 클러스터를 반영해 해석했다.",
        "- 반면 row-level machine learning 결과는 같은 아동의 반복행이 train/test에 동시에 들어갈 수 있어, `GroupKFold(StudyID)` 없이 나온 성능과 중요도는 보수적으로 봐야 한다.",
        "",
        "## 3. 분석 1: Hurdle GEE",
        f"- {hct_label_ko} 1 SD 증가는 감염 odds를 {baseline_hct_or:.2f}배로 낮췄다.",
        f"- 양성자 내부 밀도 모델에서도 {hct_label_ko} 1 SD 증가는 밀도를 {baseline_hct_density:.2f}배로 낮췄다.",
        f"- `GBP130`은 양성자 내 밀도를 {gbp_density:.2f}배로 낮춰, 감염된 경우의 기생충 부담을 줄이는 방향 신호를 유지했다.",
        "- 이 결과는 더 이상 `36개월 시점 빈혈`을 과거 감염의 예측변수로 쓰지 않기 때문에, 이전 버전보다 시간순서 면에서 훨씬 안전하다.",
        "",
        "## 4. 분석 2: Lagged Spatiotemporal GEE",
        f"- 가장 강한 지연효과는 `{strongest_lag['predictor']}`였고 효과배수는 {strongest_lag['effect']:.2f}배였다.",
        "- 강우와 기온은 같은 달보다 1~3개월 뒤의 기생충 밀도와 더 강하게 연결되었다.",
        f"- {hct_label_ko}를 함께 보정한 뒤에도 lagged climate effect가 유지되면, 기후 지연효과는 혈액학 상태와 별개로 해석할 수 있다.",
        "",
        "## 5. 분석 3: Recurrent-event Survival",
        f"- {hct_label_ko} 1 SD 증가는 재감염 hazard를 {baseline_hct_hr:.2f}배로 낮췄다.",
        f"- 반대로 `GBP130`의 hazard ratio는 {gbp_hr:.2f}배로 나타나, 항체가 순수 보호지표라기보다 누적 고노출 표지를 함께 담고 있음을 시사한다.",
        "- 따라서 항체는 `감염 후 밀도 감소`와 `장기 고노출 표지`를 동시에 가질 수 있다는 해석이 유지된다.",
        "",
        "## 6. 분석 4: Trajectory Clustering",
        f"- 가장 높은 부담군은 `{cluster2['cluster_name']}`였고 평균 pPf는 {cluster2['mean_pPf']:.0f}, 유병률은 {cluster2['prevalence_pct']:.1f}%, 평균 {cluster2['hct_measure']}는 {cluster2['mean_hct']:.1f}였다.",
        "- 이번 버전의 cluster 요약은 선택한 HCT 표현을 반영하므로, baseline 취약성 또는 방문 갱신형 혈액학 상태를 구분해서 볼 수 있다.",
        "",
        "## 7. 분석 5: Mediation",
        f"- 가장 큰 간접효과 경로는 `{med_top['pathway']}`였지만, bootstrap CI는 [{med_top['indirect_ci_low']:.6f}, {med_top['indirect_ci_high']:.6f}]로 0을 포함했다.",
        "- 따라서 이번 mediation 결과는 방향성 탐색에는 도움이 되지만, 확정적 매개효과 근거로 쓰기에는 아직 약하다.",
        "",
        "## 8. ML 시트에 대한 재해석",
        "- `추가분석!!.xlsx`의 `ML_Model_Comparison` 시트에는 `Total observations (complete cases) = 7466`, `Cross-validation = 5-fold CV`가 기록되어 있다.",
        "- 이 숫자는 독립 표본 수 400명이 아니라 반복행 수에 가까우므로, 같은 아동의 관측치가 여러 fold로 흩어졌을 가능성을 배제하기 어렵다.",
        "- 그 경우 표준오차 과소추정, time-invariant 변수 중요도 부풀림, train/test leakage가 함께 발생할 수 있다.",
        "- 따라서 해당 ML 결과는 현재 상태에선 탐색적 참고자료로만 두고, 재실행 시에는 `GroupKFold(StudyID)` 또는 아동 단위 요약자료(n=400) 기반 분석으로 교체하는 것이 맞다.",
        "",
        "## 9. 종합 결론",
        "- 사용자 지적대로 `HCT_M36`를 과거 시점 예측변수처럼 쓰는 해석은 적절하지 않았다.",
        f"- 수정 후에도 {hct_label_ko}는 감염 odds, 감염 강도, 재감염에서 일관된 보호 방향을 보였지만, 이제 그 의미는 `종료 시점 결과`가 아니라 선택한 시점 규칙에 따른 혈액학 신호로 해석해야 한다.",
        "- 기후의 지연효과와 항체의 이중 성격, 고부담 trajectory subgroup의 존재는 수정 후에도 핵심 메시지로 유지될 가능성이 높다.",
        "",
        "## 10. 다음 권고",
        f"- 본문과 슬라이드에서는 기존 `HCT_M36` 해석 문장을 모두 철회하고, 현재 번들의 `{hct_label_ko}` 기준 결과로 대체하는 것이 좋다.",
        "- baseline HCT 메인 분석과 visit-updated HCT 민감도 분석을 나란히 제시하면 혈액학 변수의 시간해석이 더 명확해진다.",
        "- ML은 반드시 `GroupKFold(StudyID)` 또는 person-level 요약 방식으로 다시 돌리는 것을 권장한다.",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run(bundle_dir: str | Path | None = None, mediation_dir: str | Path | None = None, output_dir: str | Path | None = None) -> Path:
    bundle_path = resolve_results_dir(bundle_dir)
    mediation_path = resolve_mediation_dir(bundle_path, mediation_dir)
    out_dir = ensure_output_dir(output_dir or analysis_root() / "analysis_outputs" / "top5_results_report")

    table1 = build_table1(bundle_path)
    cluster_table = build_cluster_table(bundle_path)
    mediation_table = build_mediation_table(mediation_path)

    _save_csv(table1, out_dir / "table1_model_findings.csv")
    _save_csv(cluster_table, out_dir / "table2_trajectory_clusters.csv")
    _save_csv(mediation_table, out_dir / "table3_mediation_summary.csv")

    make_forest_plot(bundle_path, out_dir / "fig1_forest_main_effects.png")
    make_lag_plot(bundle_path, out_dir / "fig2_lagged_effects.png")
    make_cluster_plot(cluster_table, out_dir / "fig3_trajectory_clusters.png")
    make_mediation_plot(mediation_table, out_dir / "fig4_mediation_effects.png")

    write_markdown_summary(bundle_path, mediation_path, table1, cluster_table, mediation_table, out_dir / "report_summary.md")
    write_korean_summary(bundle_path, mediation_path, table1, cluster_table, mediation_table, out_dir / "report_summary_ko.md")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Create summary tables and figures for analyses 1-5.")
    parser.add_argument("--bundle-dir", default=None, help="Directory containing analyses 1-4 results.")
    parser.add_argument("--mediation-dir", default=None, help="Directory containing mediation results.")
    parser.add_argument("--output-dir", default=None, help="Directory where report tables and figures will be written.")
    args = parser.parse_args()
    out_dir = run(bundle_dir=args.bundle_dir, mediation_dir=args.mediation_dir, output_dir=args.output_dir)
    print(out_dir)


if __name__ == "__main__":
    main()
