#!/usr/bin/env python3
"""Plot table ablations and both baseline models' gene performance with 95% CIs.

Dependencies: numpy, pandas, matplotlib, seaborn. No model inference or GPU is needed.

Example (run after run_performance_ci.py finishes updating its CSVs):
    python plot_performance_figures.py \
        --training-output-dir /home/jupyter/workspace/data_bucket/saved_models_final \
        --brca-results-dir /home/jupyter/workspace/data_bucket/saved_models_final/BRCA_2_Model/high_penetrance

Defaults: held-out test split; separate cancer/non-cancer figures; PNG and PDF;
outputs in TRAINING_OUTPUT_DIR/figures/performance/. Inputs are never modified.

Figure 1B (gene panel): stacked horizontal bars of cancer-cohort carrier counts
for training, validation and test. Uses TRAINING_OUTPUT_DIR/split_gene_counts.csv,
the same source used to build the gene-count table. Use --gene-counts-csv to
override that file. Counts may overlap across genes.

To generate only the gene panel from a count CSV:
    python plot_performance_figures.py --training-output-dir /path/to/results \\
        --figures gene-panel --gene-counts-csv /path/to/gene_counts.csv

Figure 1: AUROC, AUPRC (average precision), and AUPRC/prevalence lift, with
full-history and pre-malignancy estimates next to each other for every table
configuration, explicitly including the conditions + medications baseline.
Figure 2: separate full-history and pre-malignancy per-gene AUROC and AUPRC-lift
plots, with genes ranked independently by AUROC in each history. Figure 3A
compares BRCA1/2 estimates from the overall gene-panel model and the
BRCA1/BRCA2-only model, with saved 95% CIs.
Figure 1's AUPRC-lift axis is capped at 2x; Figures 2 and 3A default to 20x.
Arrows mark estimates or CIs beyond the displayed range. Change the Figure 2/3A
limit with --lift-max.

The script consumes the *_ci95_low/high columns from run_performance_ci.py.
It does not estimate new intervals or treat the trained baseline model as the
lift denominator. Lift = AUPRC / prevalence in that exact evaluation sample.
Known undefined CIs (fewer than two cases/controls or a missing class) are shown
without whiskers; missing intervals for otherwise estimable rows are errors.
Saved CSVs contain every plotted value and its original interval endpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns


SEABORN_COLORS = sns.color_palette("colorblind", 5).as_hex()
BASELINE = "baseline__conditions_drugs__survey__train_cancer__no_projection"
NO_SURVEY_HINT = "conditions_drugs__no_survey"
PERIODS = ("full_history", "pre_malignancy")
PERIOD_STYLE = {
    "full_history": ("Full history (FH)", SEABORN_COLORS[0], "o", -0.13),
    "pre_malignancy": ("Pre-malignancy (PM)", SEABORN_COLORS[1], "s", 0.13),
}
CONFIGURATIONS = (
    ("baseline", BASELINE, "Diagnosis + medications\nFamily-history survey included"),
    ("baseline_without_survey", NO_SURVEY_HINT, "Diagnosis + medications\nFamily-history survey omitted"),
    ("medications_only", "medications_only__survey__train_cancer__no_projection", "Medications\nonly"),
    ("diagnosis_only", "diagnosis_only__survey__train_cancer__no_projection", "Diagnosis\nonly"),
    ("medications_diagnosis_measurements", "medications_diagnosis_measurements__survey__train_cancer__no_projection", "Baseline +\nmeasurements"),
    ("medications_diagnosis_procedures", "medications_diagnosis_procedures__survey__train_cancer__no_projection", "Baseline +\nprocedures"),
)
SURVEY_ONLY_CONFIGURATIONS = (
    ("survey_cancer", "Survey only\nCancer-only training", SEABORN_COLORS[2], "D"),
    ("survey_cancer_non_cancer", "Survey only\nCancer + non-cancer training", SEABORN_COLORS[4], "^"),
)
CONFIGURATION_LABELS = [item[2] for item in CONFIGURATIONS] + [item[1] for item in SURVEY_ONLY_CONFIGURATIONS]
BRCA_SERIES = (
    ("overall_full_history", "Overall model · FH", SEABORN_COLORS[0]),
    ("overall_pre_malignancy", "Overall model · PM", SEABORN_COLORS[1]),
    ("brca_only_full_history", "BRCA1/BRCA2-only model · FH", SEABORN_COLORS[2]),
    ("brca_only_pre_malignancy", "BRCA1/BRCA2-only model · PM", SEABORN_COLORS[4]),
)
METRICS = ("roc_auc", "pr_auc", "pr_auc_lift")
PANEL_SPLITS = ("train", "validation", "test")
PANEL_STYLE = {
    "train": ("Training", "#315A82", "#FFFFFF"),
    "validation": ("Validation", "#187D73", "#FFFFFF"),
    "test": ("Test", "#E6AB48", "#30220B"),
}
TABLE_LIFT_MAX = 2.0
UNDEFINED_CI = {"missing_class", "fewer_than_two_in_a_class"}


def require_columns(frame, columns, source):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source}: missing columns: {', '.join(missing)}")


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    return pd.read_csv(path)


def prepare_metrics(frame, metrics, source):
    """Keep recorded endpoints intact, including CIs not containing the estimate."""
    frame = frame.copy()
    needed = [name for metric in metrics for name in (metric, metric + "_ci95_low", metric + "_ci95_high")]
    require_columns(frame, needed, source)
    for name in needed:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    require_columns(frame, ["prevalence"], source)
    frame["prevalence"] = pd.to_numeric(frame.prevalence, errors="raise")
    if ((frame.prevalence < 0) | (frame.prevalence > 1) | ~np.isfinite(frame.prevalence)).any():
        raise ValueError(f"{source}: prevalence must be finite and between 0 and 1.")
    for metric in metrics:
        value = frame[metric].to_numpy(dtype=float)
        low = frame[metric + "_ci95_low"].to_numpy(dtype=float)
        high = frame[metric + "_ci95_high"].to_numpy(dtype=float)
        complete = np.isfinite(low) & np.isfinite(high)
        incomplete = np.isfinite(low) != np.isfinite(high)
        status = frame.get("ci_status", pd.Series("", index=frame.index)).fillna("")
        unavailable = status.isin(UNDEFINED_CI).to_numpy()
        if incomplete.any() or ((~complete) & ~unavailable).any():
            raise ValueError(
                f"{source}: missing {metric} confidence intervals. Finish run_performance_ci.py "
                "for this split before plotting; intervals are not fabricated."
            )
        if (np.isinf(value) | np.isinf(low) | np.isinf(high)).any():
            raise ValueError(f"{source}: infinite {metric} value or CI endpoint.")
        if ((low > high) & complete).any() or (complete & ~np.isfinite(value)).any():
            raise ValueError(f"{source}: invalid {metric} interval or missing point estimate.")
        if (unavailable & complete).any():
            raise ValueError(f"{source}: {metric} CI conflicts with ci_status.")
        if ((~np.isfinite(value)) & ~unavailable).any():
            raise ValueError(f"{source}: {metric} is undefined without a recorded explanation.")
        for values in (value, low, high):
            finite = values[np.isfinite(values)]
            if (finite < 0).any() or (metric != "pr_auc_lift" and (finite > 1).any()):
                raise ValueError(f"{source}: {metric} is outside its valid range.")
        if metric == "pr_auc_lift":
            require_columns(frame, ["pr_auc"], source)
            ap = pd.to_numeric(frame.pr_auc, errors="raise").to_numpy(dtype=float)
            prevalence = frame.prevalence.to_numpy(dtype=float)
            eligible = np.isfinite(value) & (prevalence > 0)
            if not np.allclose(value[eligible], ap[eligible] / prevalence[eligible], rtol=1e-4, atol=1e-7):
                raise ValueError(f"{source}: lift does not equal AUPRC / evaluation prevalence.")
    return frame


def table_rows(frame, split, cohort, source):
    require_columns(frame, ["experiment_id", "split", "cohort"], source)
    subset = frame.loc[(frame["split"] == split) & (frame.cohort == cohort)].copy()
    if subset.empty:
        raise ValueError(f"{source}: no rows for split={split}, cohort={cohort}.")
    rows = []
    for index, row in subset.iterrows():
        experiment_id = str(row.experiment_id)
        if "/" in experiment_id:
            prefix, core = experiment_id.split("/", 1)
        else:
            prefix, core = None, experiment_id

        if prefix == "shared_survey_controls" or core.startswith("survey_only__"):
            if "train_cancer_and_non_cancer" in core:
                rows.append((index, "survey_only", "survey_cancer_non_cancer", len(CONFIGURATIONS) + 1,
                             SURVEY_ONLY_CONFIGURATIONS[1][1]))
            elif "train_cancer" in core:
                rows.append((index, "survey_only", "survey_cancer", len(CONFIGURATIONS),
                             SURVEY_ONLY_CONFIGURATIONS[0][1]))
            continue

        if prefix not in PERIODS:
            continue
        if core == BASELINE:
            config_index = 0
        elif NO_SURVEY_HINT in core:
            config_index = 1
        else:
            config_index = next((i for i, (_, name, _) in enumerate(CONFIGURATIONS[2:], start=2)
                                 if core == name), None)
            if config_index is None:
                continue
        config_key, _, config_label = CONFIGURATIONS[config_index]
        rows.append((index, prefix, config_key, config_index, config_label))

    selected = subset.loc[[row[0] for row in rows]].copy()
    if rows:
        metadata = pd.DataFrame(
            [(period, key, order, label) for _, period, key, order, label in rows],
            index=[row[0] for row in rows],
            columns=["history_period", "configuration_key", "configuration_order", "configuration_label"],
        )
        selected = pd.concat([selected, metadata], axis=1)
    if selected.empty:
        raise ValueError(f"{source}: no recognized ablation rows for split={split}, cohort={cohort}.")
    if selected.experiment_id.duplicated().any():
        raise ValueError(f"{source}: duplicate table configuration/period rows.")
    expected = {(period, key) for period in PERIODS for key, _, _ in CONFIGURATIONS}
    expected.update({("survey_only", key) for key, _, _, _ in SURVEY_ONLY_CONFIGURATIONS})
    present = set(zip(selected.history_period, selected.configuration_key))
    missing = sorted(f"{period}/{key}" for period, key in expected - present)
    if missing:
        raise ValueError(f"{source}: expected both history periods for the table ablations and both "
                         "survey-only models. Missing: " + ", ".join(missing)
                         + ". Use comparison_metrics.csv, not table_ablation_test_metrics.csv.")
    if "period" in selected:
        period_map = {"fh": "full_history", "pm": "pre_malignancy"}
        saved_period = selected.period.astype(str).str.lower().map(period_map).fillna(selected.period)
        has_period = selected.history_period.isin(PERIODS) & selected.period.notna()
        if (has_period & saved_period.astype(str).ne(selected.history_period.astype(str))).any():
            raise ValueError(f"{source}: period disagrees with experiment_id.")
    selected["plot_configuration"] = selected.configuration_key
    selected["configuration_label"] = selected.configuration_label.str.replace("\n", " ", regex=False)
    return prepare_metrics(selected.sort_values(["configuration_order", "history_period"]), METRICS, source)


def gene_rows(frame, split, cohort, source, requested_genes=None, order="auroc", period="full_history"):
    require_columns(frame, ["gene", "split", "cohort"], source)
    selected = frame.loc[(frame["split"] == split) & (frame.cohort == cohort)].copy()
    if "experiment_id" in selected:
        selected = selected.loc[selected.experiment_id == f"{period}/{BASELINE}"].copy()
    if "period" in selected:
        selected = selected.loc[selected.period == period].copy()
    if selected.empty:
        raise ValueError(f"{source}: no {period} baseline genes for split={split}, cohort={cohort}.")
    if selected.gene.isna().any() or selected.gene.duplicated().any():
        raise ValueError(f"{source}: gene names must be present and unique within this baseline/cohort/split.")
    selected["gene"] = selected.gene.astype(str)
    if requested_genes:
        if len(set(requested_genes)) != len(requested_genes):
            raise ValueError("--genes must not contain duplicates.")
        missing = sorted(set(requested_genes) - set(selected.gene))
        if missing:
            raise ValueError("Requested genes missing from this baseline: " + ", ".join(missing))
        selected = selected.set_index("gene").loc[requested_genes].reset_index()
    selected = prepare_metrics(selected, ("roc_auc", "pr_auc_lift"), source)
    if not requested_genes:
        if order == "auroc":
            selected = selected.sort_values(["roc_auc", "gene"], ascending=[False, True], na_position="last")
        elif order == "alphabetical":
            selected = selected.sort_values("gene")
    selected["gene_order"] = np.arange(len(selected))
    selected["history_period"] = period
    selected["experiment_id"] = f"{period}/{BASELINE}"
    selected["is_overall"] = False
    return selected.reset_index(drop=True)


def overall_model_rows(frame, split, cohort, source):
    require_columns(frame, ["experiment_id", "split", "cohort"], source)
    rows = []
    for period in PERIODS:
        selected = frame.loc[(frame["split"] == split) & (frame.cohort == cohort)
                             & (frame.experiment_id == f"{period}/{BASELINE}")].copy()
        if len(selected) != 1:
            raise ValueError(f"{source}: expected one overall baseline row for {period}/{split}/{cohort}; "
                             f"found {len(selected)}.")
        selected = prepare_metrics(selected, ("roc_auc", "pr_auc_lift"), source)
        selected["gene"] = "Overall model (any-gene target)"
        selected["gene_label"] = "Overall model (any-gene target)"
        selected["history_period"] = period
        selected["is_overall"] = True
        rows.append(selected)
    return pd.concat(rows, ignore_index=True)


def paired_gene_rows(tables, sources, split, cohort, requested_genes=None, order="auroc",
                     overall_frame=None, overall_source=None):
    full = gene_rows(tables["full_history"], split, cohort, sources["full_history"],
                     requested_genes, order, period="full_history")
    pre = gene_rows(tables["pre_malignancy"], split, cohort, sources["pre_malignancy"],
                    requested_genes, order, period="pre_malignancy")
    if set(full.gene) != set(pre.gene):
        raise ValueError("The two baseline models have different gene sets. Use --genes to select "
                         "a common subset explicitly. Missing from full history: "
                         + ", ".join(sorted(set(pre.gene) - set(full.gene)))
                         + "; missing from pre-malignancy: "
                         + ", ".join(sorted(set(full.gene) - set(pre.gene))))
    if overall_frame is None or overall_source is None:
        raise ValueError("Overall model results are required to add the overall metrics row.")
    overall = overall_model_rows(overall_frame, split, cohort, overall_source)
    overall_full = overall.loc[overall.history_period.eq("full_history")].copy()
    overall_full["gene_order"] = len(full)
    overall_pre = overall.loc[overall.history_period.eq("pre_malignancy")].copy()
    overall_pre["gene_order"] = len(pre)
    full["gene_label"] = full.gene
    pre["gene_label"] = pre.gene
    for part in (full, pre):
        count_col = next((column for column in ("n_pos", "ci_n_pos") if column in part), None)
        if count_col:
            counts = pd.to_numeric(part[count_col], errors="coerce")
            part["gene_label"] = [f"{gene}  (n={int(count):,})" if pd.notna(count) else gene
                                  for gene, count in zip(part.gene, counts)]
    return pd.concat([full, overall_full, pre, overall_pre], ignore_index=True)


def brca_comparison_rows(full_panel_rows, brca_frame, split, cohort, source):
    """Pair BRCA1/2 rows from the full panel and two-gene model for both histories."""
    require_columns(brca_frame, ["gene", "split", "cohort", "roc_auc", "pr_auc_lift"], source)
    genes = ("BRCA1", "BRCA2")
    parts = []

    full_panel = full_panel_rows.loc[
        (~full_panel_rows.is_overall.astype(bool))
        & full_panel_rows.gene.astype(str).str.upper().isin(genes)
    ].copy()
    if full_panel.empty:
        raise ValueError("The overall-model per-gene results do not contain BRCA1 and BRCA2.")
    full_panel["gene"] = full_panel.gene.astype(str).str.upper()
    for period in PERIODS:
        overall = full_panel.loc[full_panel.history_period.eq(period)].copy()
        if set(overall.gene) != set(genes) or overall.gene.duplicated().any():
            raise ValueError(f"Overall-model per-gene results need one BRCA1 and BRCA2 row for {period}.")
        overall["series"] = "overall_" + period
        parts.append(overall)

        selected = brca_frame.loc[
            (brca_frame.split.astype(str).str.lower() == split)
            & (brca_frame.cohort.astype(str).str.lower() == cohort)
            & brca_frame.gene.astype(str).str.upper().isin(genes)
        ].copy()
        if "experiment_id" in selected:
            selected = selected.loc[
                selected.experiment_id.astype(str) == f"{period}/{BASELINE}"
            ].copy()
        elif "period" in selected:
            period_map = {
                "fh": "full_history", "full": "full_history", "full_history": "full_history",
                "pm": "pre_malignancy", "pre": "pre_malignancy",
                "pre_malignancy": "pre_malignancy", "pre-malignancy": "pre_malignancy",
            }
            normalized = selected.period.astype(str).str.strip().str.lower().map(period_map)
            selected = selected.loc[normalized.eq(period)].copy()
        else:
            raise ValueError(f"{source}: expected experiment_id or period to identify the history window.")
        if set(selected.gene.astype(str).str.upper()) != set(genes) or selected.gene.astype(str).str.upper().duplicated().any():
            raise ValueError(f"{source}: expected one BRCA1 and BRCA2 row for {period}/{split}/{cohort}.")
        selected["gene"] = selected.gene.astype(str).str.upper()
        selected = prepare_metrics(selected, ("roc_auc", "pr_auc_lift"), source)
        selected["history_period"] = period
        selected["is_overall"] = False
        selected["series"] = "brca_only_" + period
        parts.append(selected)

    paired = pd.concat(parts, ignore_index=True, sort=False)
    if paired.duplicated(["gene", "series"]).any():
        raise ValueError("BRCA comparison contains duplicate gene/model/history rows.")
    expected = {(gene, key) for gene in genes for key, _, _ in BRCA_SERIES}
    present = set(zip(paired.gene, paired.series))
    if present != expected:
        missing = sorted(expected - present)
        raise ValueError("BRCA comparison is missing rows: " + ", ".join(f"{gene}/{series}" for gene, series in missing))
    return paired


def draw_saved_cis(ax, positions, frame, metric, color, horizontal=False):
    """Draw the saved asymmetric CIs around Seaborn-rendered point estimates."""
    values = frame[metric].to_numpy(dtype=float)
    low = frame[metric + "_ci95_low"].to_numpy(dtype=float)
    high = frame[metric + "_ci95_high"].to_numpy(dtype=float)
    finite = np.isfinite(values)
    have_ci = np.isfinite(low) & np.isfinite(high) & finite
    if horizontal:
        ax.hlines(positions[have_ci], low[have_ci], high[have_ci], color=color, lw=1.8, alpha=0.9, zorder=3)
        for endpoints in (low, high):
            ax.scatter(endpoints[have_ci], positions[have_ci], marker="|", color=color, s=48, zorder=3)
        for position in positions[~finite]:
            ax.text(0.015, position, "n/a", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="#666666")
    else:
        ax.vlines(positions[have_ci], low[have_ci], high[have_ci], color=color, lw=1.8, alpha=0.9, zorder=3)
        for endpoints in (low, high):
            ax.scatter(positions[have_ci], endpoints[have_ci], marker="_", color=color, s=56, zorder=3)
        for position in positions[~finite]:
            ax.text(position, 0.025, "n/a", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="#666666")


def set_metric_axis(ax, frame, metric, horizontal=False):
    values = np.concatenate([frame[c].to_numpy(dtype=float) for c in
                             (metric, metric + "_ci95_low", metric + "_ci95_high")])
    values = values[np.isfinite(values)]
    upper = max(float(values.max()) * 1.12, 0.01) if len(values) else 1.0
    if metric == "roc_auc":
        limits = (0, 1)
        reference = 0.5
    elif metric == "pr_auc":
        limits = (0, min(1, max(upper, float(frame.prevalence.max()) * 1.15)))
        reference = None
    else:
        limits = (0, max(1.15, upper))
        reference = 1
    if horizontal:
        ax.set_xlim(*limits)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        if reference is not None:
            ax.axvline(reference, color="#667085", ls=(0, (4, 3)), lw=1.15, zorder=1)
        ax.grid(axis="x", color="white", lw=1.0, alpha=1.0, zorder=0)
        ax.grid(axis="y", visible=False)
    else:
        ax.set_ylim(*limits)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if reference is not None:
            ax.axhline(reference, color="#667085", ls=(0, (4, 3)), lw=1.15, zorder=1)
        ax.grid(axis="y", color="white", lw=1.0, alpha=1.0, zorder=0)
        ax.grid(axis="x", visible=False)
    if metric == "pr_auc_lift":
        formatter = FuncFormatter(lambda value, _: f"{value:g}×")
        (ax.xaxis if horizontal else ax.yaxis).set_major_formatter(formatter)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def interval_note(frame, metrics):
    missing_ci = any((np.isfinite(frame[metric]) & ~np.isfinite(frame[metric + "_ci95_low"])).any() for metric in metrics)
    missing_point = any((~np.isfinite(frame[metric])).any() for metric in metrics)
    note = "Points: estimates; whiskers: pointwise 95% confidence intervals."
    if missing_ci:
        note += " Open points: CI unavailable (insufficient cases or controls)."
    if missing_point:
        note += " n/a: metric undefined (missing class)."
    return note


def table_figure(frame, split, cohort, lift_max=TABLE_LIFT_MAX):
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 7.3), sharex=True)
    for index, (ax, metric, ylabel) in enumerate(zip(
        axes, METRICS,
        ("Area under ROC curve", "Average precision", "AUPRC / evaluation prevalence"),
    )):
        sequence_rows = frame.loc[frame.history_period.isin(PERIODS)]
        sns.pointplot(
            data=sequence_rows,
            x="plot_configuration",
            y=metric,
            hue="history_period",
            order=[item[0] for item in CONFIGURATIONS]
                 + [item[0] for item in SURVEY_ONLY_CONFIGURATIONS],
            hue_order=list(PERIODS),
            palette={period: PERIOD_STYLE[period][1] for period in PERIODS},
            markers=[PERIOD_STYLE[period][2] for period in PERIODS],
            linestyles=["none", "none"],
            dodge=0.26,
            errorbar=None,
            legend=False,
            ax=ax,
        )
        for period in PERIODS:
            _, color, _, offset = PERIOD_STYLE[period]
            rows = frame.loc[frame.history_period == period].sort_values("configuration_order")
            draw_saved_cis(ax, rows.configuration_order.to_numpy(dtype=float) + offset,
                           rows, metric, color)
        for config_key, _, color, marker in SURVEY_ONLY_CONFIGURATIONS:
            rows = frame.loc[frame.configuration_key == config_key]
            sns.pointplot(data=rows, x="plot_configuration", y=metric,
                          order=[item[0] for item in CONFIGURATIONS]
                                + [item[0] for item in SURVEY_ONLY_CONFIGURATIONS],
                          color=color, markers=marker, linestyles="none", errorbar=None,
                          legend=False, ax=ax)
            draw_saved_cis(ax, rows.configuration_order.to_numpy(dtype=float), rows, metric, color)
        set_metric_axis(ax, frame, metric)
        if metric == "pr_auc_lift":
            ax.set_ylim(0, lift_max)
            for period in PERIODS:
                _, color, marker, offset = PERIOD_STYLE[period]
                rows = frame.loc[frame.history_period.eq(period)]
                overflow = (rows[metric].gt(lift_max)
                            | rows[metric + "_ci95_high"].gt(lift_max)).to_numpy()
                if overflow.any():
                    x = rows.configuration_order.to_numpy(dtype=float)[overflow] + offset
                    ax.scatter(x, np.full(int(overflow.sum()), lift_max), marker="^",
                               color=color, s=36, clip_on=False, zorder=5)
            for config_key, _, color, marker in SURVEY_ONLY_CONFIGURATIONS:
                rows = frame.loc[frame.configuration_key.eq(config_key)]
                overflow = (rows[metric].gt(lift_max)
                            | rows[metric + "_ci95_high"].gt(lift_max)).to_numpy()
                if overflow.any():
                    x = rows.configuration_order.to_numpy(dtype=float)[overflow]
                    ax.scatter(x, np.full(int(overflow.sum()), lift_max), marker="^",
                               color=color, s=36, clip_on=False, zorder=5)
        if metric == "roc_auc":
            ax.set_ylim(0.45, 0.70)
            ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
        if metric == "pr_auc" and np.allclose(frame.prevalence, frame.prevalence.iloc[0]):
            ax.axhline(frame.prevalence.iloc[0], color="#777777", ls="--", lw=1)
        ax.text(0.5, 1.045, ("(i)", "(ii)", "(iii)")[index], transform=ax.transAxes,
                ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#344054")
        ax.set_ylabel(ylabel, color="#344054", labelpad=8)
        ax.set_xticks(np.arange(len(CONFIGURATION_LABELS)), CONFIGURATION_LABELS,
                      fontsize=8.8, rotation=35, ha="right", rotation_mode="anchor")
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.set_xlim(-0.55, len(CONFIGURATION_LABELS) - 0.45)
        ax.tick_params(axis="x", length=0, pad=11, colors="#475467")
        ax.tick_params(axis="y", colors="#475467")
    handles = [Line2D([], [], color=PERIOD_STYLE[p][1], marker=PERIOD_STYLE[p][2], linestyle="none",
                      markersize=7, label=PERIOD_STYLE[p][0]) for p in PERIODS]
    handles.extend(Line2D([], [], color=color, marker=marker, linestyle="none", markersize=7, label=label.replace("\n", " "))
                   for _, label, color, marker in SURVEY_ONLY_CONFIGURATIONS)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2,
               frameon=False, columnspacing=1.7, handletextpad=0.55, fontsize=9.2)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.36, top=0.87, wspace=0.30)
    sns.despine(fig=fig, top=True, right=True)
    return fig


def gene_figure(frame, split, cohort, lift_max=20.0):
    gene_rows_only = frame.loc[~frame.is_overall.astype(bool)]
    n_genes = gene_rows_only.gene.nunique()
    height = max(8.4, 3.6 + 0.5 * (n_genes + 1))
    fig, axes = plt.subplots(2, 2, figsize=(13.0, height), sharey="row", sharex="col")
    metrics = (
        ("roc_auc", "Area under ROC curve"),
        ("pr_auc_lift", "AUPRC / gene-specific evaluation prevalence"),
    )
    graph_numbers = ("(i)", "(ii)", "(iii)", "(iv)")
    for row_index, period in enumerate(PERIODS):
        rows = frame.loc[frame.history_period.eq(period)].sort_values("gene_order")
        genes = rows.loc[~rows.is_overall.astype(bool)]
        positions = rows.gene_order.to_numpy(dtype=float)
        _, color, marker, _ = PERIOD_STYLE[period]
        labels = rows.gene_label.tolist()
        for column_index, (metric, xlabel) in enumerate(metrics):
            ax = axes[row_index, column_index]
            for position in genes.gene_order.to_numpy(dtype=float)[::2]:
                ax.axhspan(position - 0.5, position + 0.5, color="#EEF2F7", zorder=0)
            sns.pointplot(
                data=rows,
                x=metric,
                y="gene_label",
                order=labels,
                orient="h",
                color=color,
                markers=marker,
                linestyles="none",
                errorbar=None,
                legend=False,
                ax=ax,
            )
            draw_saved_cis(ax, positions, rows, metric, color, horizontal=True)
            # The overall-model row follows the genes directly, with only a divider.
            ax.axhline(n_genes - 0.5, color="#555555", lw=1.1, zorder=4)
            set_metric_axis(ax, frame, metric, horizontal=True)
            if metric == "pr_auc_lift":
                ax.set_xlim(0, lift_max)
                overflow = (rows[metric].gt(lift_max)
                            | rows[metric + "_ci95_high"].gt(lift_max)).to_numpy()
                if overflow.any():
                    ax.scatter(np.full(int(overflow.sum()), lift_max), positions[overflow],
                               marker=">", color=color, s=38, clip_on=False, zorder=5)
            ax.text(0.5, 1.025, graph_numbers[row_index * 2 + column_index],
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=10.5,
                    fontweight="bold", color="#344054")
            ax.set_xlabel(xlabel)
            ax.tick_params(axis="y", length=0, pad=9)
            ax.tick_params(axis="x", colors="#475467")
            ax.set_ylim(len(rows) - 0.5, -0.5)
        axes[row_index, 0].set_yticks(positions, labels, fontsize=8.8)
        axes[row_index, 0].get_yticklabels()[-1].set_fontweight("bold")
        axes[row_index, 0].get_yticklabels()[-1].set_color("#172B4D")
    legend_handles = [
        Line2D([], [], color=PERIOD_STYLE[period][1], marker=PERIOD_STYLE[period][2],
               linestyle="none", markersize=7, label=PERIOD_STYLE[period][0])
        for period in PERIODS
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.62, 0.995),
               ncol=2, frameon=False, columnspacing=1.7, handletextpad=0.55, fontsize=9.2)
    fig.subplots_adjust(left=0.24, right=0.98, bottom=0.07, top=0.91, hspace=0.16, wspace=0.24)
    sns.despine(fig=fig, top=True, right=True)
    return fig


class MissingPanelCounts(ValueError):
    """The available metrics do not contain all three patient splits."""


def gene_panel_counts(frame, source, requested_genes=None, order="total"):
    """Read and aggregate counts using the original gene-panel table's rules."""
    frame = frame.copy()
    require_columns(frame, ["gene"], source)
    if "cohort" in frame:
        frame = frame.loc[frame.cohort.astype(str).str.lower().eq("cancer")]
    if frame.empty:
        raise MissingPanelCounts(f"{source}: no cancer-cohort gene counts were found.")

    count_col = next(
        (column for column in ("n_positive", "positive_patients", "positive_count",
                               "n_pos", "ci_n_pos") if column in frame),
        None,
    )
    has_patient_rows = {"patient_id", "split"}.issubset(frame.columns) and count_col is None
    if "split" in frame and (count_col is not None or has_patient_rows):
        aliases = {"training": "train", "val": "validation", "valid": "validation",
                   "testing": "test"}
        frame["split"] = frame.split.astype(str).str.lower().str.strip().replace(aliases)
        frame = frame.loc[frame.split.isin(PANEL_SPLITS)].copy()
        if has_patient_rows:
            require_columns(frame, ["patient_id"], source)
            if frame[["patient_id", "gene"]].isna().any().any():
                raise ValueError(f"{source}: patient_id and gene must be present.")
            frame = (frame.groupby(["gene", "split"]).patient_id.nunique()
                     .rename("n_positive").reset_index())
            count_col = "n_positive"
        elif count_col is not None:
            frame[count_col] = pd.to_numeric(frame[count_col], errors="raise")
            values = frame[count_col].to_numpy(dtype=float)
            if (~np.isfinite(values) | (values < 0) | (values != np.floor(values))).any():
                raise ValueError(f"{source}: positive-patient counts must be nonnegative integers.")
        if frame.empty:
            raise MissingPanelCounts(f"{source}: no train, validation, or test counts were found.")
        counts = frame.pivot_table(index="gene", columns="split", values=count_col,
                                   aggfunc="sum", fill_value=0)
        for split in PANEL_SPLITS:
            if split not in counts:
                counts[split] = 0
        frame = counts[list(PANEL_SPLITS)].reset_index()
    else:
        aliases = {"n_train": "train", "n_validation": "validation",
                   "n_test": "test", "n_val": "validation", "val": "validation"}
        frame = frame.rename(columns={key: value for key, value in aliases.items()
                                      if key in frame and value not in frame})

    missing = [split for split in PANEL_SPLITS if split not in frame]
    if missing or frame.empty:
        raise MissingPanelCounts(
            f"{source}: missing split counts for {', '.join(missing) or 'all splits'}."
        )
    frame = frame[["gene", *PANEL_SPLITS]].copy()
    if frame.gene.isna().any() or frame.gene.duplicated().any():
        raise ValueError(f"{source}: gene names must be present and unique after aggregation.")
    frame["gene"] = frame.gene.astype(str)
    if frame[list(PANEL_SPLITS)].isna().any().any():
        raise ValueError(f"{source}: split counts contain missing values.")
    for split in PANEL_SPLITS:
        values = pd.to_numeric(frame[split], errors="raise").to_numpy(dtype=float)
        if (~np.isfinite(values) | (values < 0) | (values != np.floor(values))).any():
            raise ValueError(f"{source}: {split} counts must be nonnegative integers.")
        frame[split] = values.astype(np.int64)
    if requested_genes:
        if len(set(requested_genes)) != len(requested_genes):
            raise ValueError("--genes must not contain duplicates.")
        absent = sorted(set(requested_genes) - set(frame.gene))
        if absent:
            raise ValueError("Requested genes missing from count data: " + ", ".join(absent))
        frame = frame.set_index("gene").loc[requested_genes].reset_index()
    elif order == "total":
        frame["total"] = frame[list(PANEL_SPLITS)].sum(axis=1)
        frame = frame.sort_values(["total", "gene"], ascending=[False, True])
    elif order == "alphabetical":
        frame = frame.sort_values("gene")
    frame["total"] = frame[list(PANEL_SPLITS)].sum(axis=1)
    frame["cohort"] = "cancer"
    frame["history_period"] = "full_history"
    return frame.reset_index(drop=True)


def gene_panel_figure(frame):
    """Stack split counts and place train/validation/test totals beside each bar."""
    n = len(frame)
    fig, ax = plt.subplots(figsize=(10.8, max(3.1, 0.34 * n + 1.8)))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    y = np.arange(n)
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#F1F5F9", zorder=0)
    totals = frame.total.to_numpy(dtype=float)
    max_total = max(float(totals.max()), 1.0)
    ax.set_xlim(0, max_total * 1.25)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#CBD5E1", linewidth=0.65, alpha=0.7)
    ax.grid(axis="y", visible=False)
    left = np.zeros(n)
    for split in PANEL_SPLITS:
        values = frame[split].to_numpy(dtype=float)
        ax.barh(y, values, left=left, height=0.72, color=PANEL_STYLE[split][1],
                edgecolor="white", linewidth=0.9, zorder=3)
        left += values
    ax.set_yticks(y, frame.gene, fontstyle="italic", fontsize=10, color="#1E293B")
    ax.set_ylabel("Gene", fontsize=10, color="#334155", labelpad=12)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", length=3, colors="#475569", labelsize=9)
    ticks = MaxNLocator(nbins=7, integer=True, min_n_ticks=2).tick_values(0, max_total)
    ax.set_xticks([v for v in ticks if 0 <= v <= max_total])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.set_xlabel("Patients with a pathogenic or likely pathogenic variant",
                  fontsize=10, color="#334155", labelpad=9)
    sns.despine(ax=ax, top=True, right=True, left=True)
    ax.spines["bottom"].set_color("#CBD5E1")
    handles = [Patch(facecolor=PANEL_STYLE[s][1], edgecolor="none",
                     label=PANEL_STYLE[s][0]) for s in PANEL_SPLITS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.13, 0.995),
               ncol=3, frameon=False, fontsize=10, handlelength=1.5,
               handleheight=0.85, columnspacing=1.7, borderaxespad=0)
    fig.subplots_adjust(left=0.13, right=0.98, top=1 - 0.57 / fig.get_figheight(),
                        bottom=0.65 / fig.get_figheight())
    for i, row in frame.iterrows():
        split_counts = "/".join(f"{int(row[split]):,}" for split in PANEL_SPLITS)
        ax.annotate(split_counts, xy=(float(row.total), i), xytext=(6, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=8.5, fontweight="medium", color="#334155",
                    clip_on=False, zorder=4)
    return fig


def brca_comparison_figure(frame, split, cohort, lift_max=20.0):
    """Grouped Seaborn bars compare BRCA1/2 metrics across the two models and histories."""
    genes = ["BRCA1", "BRCA2"]
    series_labels = [label for _, label, _ in BRCA_SERIES]
    palette = {label: color for _, label, color in BRCA_SERIES}
    plot = frame.copy()
    label_by_series = {key: label for key, label, _ in BRCA_SERIES}
    plot["series_label"] = plot.series.map(label_by_series)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.0))

    for index, (ax, metric, ylabel) in enumerate(zip(
        axes, ("roc_auc", "pr_auc_lift"), ("AUROC", "AUPRC lift"),
    )):
        sns.barplot(
            data=plot,
            x="gene",
            y=metric,
            hue="series_label",
            order=genes,
            hue_order=series_labels,
            palette=palette,
            errorbar=None,
            width=0.82,
            saturation=1,
            edgecolor="white",
            linewidth=0.8,
            ax=ax,
        )

        # Use the saved asymmetric CI endpoints as whiskers; do not let the
        # plotting library recompute intervals from the plotted point values.
        n_series = len(series_labels)
        group_width = 0.82
        bar_width = group_width / n_series
        for gene_index, gene in enumerate(genes):
            for series_index, series_label in enumerate(series_labels):
                row = plot.loc[plot.gene.eq(gene) & plot.series_label.eq(series_label)]
                if len(row) != 1:
                    raise ValueError(f"Expected one {gene}/{series_label} row in BRCA comparison data.")
                value = float(row[metric].iloc[0])
                low = float(row[metric + "_ci95_low"].iloc[0])
                high = float(row[metric + "_ci95_high"].iloc[0])
                x = gene_index - group_width / 2 + (series_index + 0.5) * bar_width
                if np.isfinite(value):
                    cap = bar_width * 0.28
                    if np.isfinite(low) and np.isfinite(high):
                        low_draw = max(0.0, min(lift_max, low)) if metric == "pr_auc_lift" else low
                        high_draw = min(lift_max, high) if metric == "pr_auc_lift" else high
                        ax.vlines(x, low_draw, high_draw, color="#263746", lw=1.15, zorder=5)
                        ax.hlines([low_draw, high_draw], x - cap, x + cap,
                                  color="#263746", lw=1.15, zorder=5)
                    if metric == "pr_auc_lift" and (value > lift_max or (np.isfinite(high) and high > lift_max)):
                        ax.scatter([x], [lift_max], marker="^", color=palette[series_label],
                                   s=38, clip_on=False, zorder=6)

        set_metric_axis(ax, plot, metric)
        if metric == "pr_auc_lift":
            ax.set_ylim(0, lift_max)
        ax.set_xlabel("Gene")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(genes)), genes, fontweight="bold")
        ax.tick_params(axis="x", length=0, pad=8)
        if ax.get_legend() is not None:
            handles, legend_labels = ax.get_legend_handles_labels()
            ax.get_legend().remove()
        ax.text(0.5, 1.035, ("(i)", "(ii)")[index], transform=ax.transAxes,
                ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#344054")

    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.55, 0.99),
               ncol=2, frameon=False, columnspacing=1.7, handletextpad=0.55, fontsize=9.0)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.80, wspace=0.24)
    sns.despine(fig=fig, top=True, right=True)
    return fig


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(fig, frame, name, source, output, formats, dpi, figure_kind, lift_max=20.0):
    paths = []
    for suffix in formats:
        path = output / f"{name}.{suffix}"
        fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    data_path = output / f"{name}__plotted_data.csv"
    if figure_kind == "gene-panel":
        frame.to_csv(data_path, index=False)
        sources = [source] if isinstance(source, Path) else list(dict.fromkeys(source))
        metadata = {
            "figure_kind": figure_kind, "source_csvs": [str(path) for path in sources],
            "source_sha256": {str(path): file_hash(path) for path in sources},
            "figures": [p.name for p in paths], "plotted_data": data_path.name,
            "cohort": "cancer", "history_period": "full_history",
            "split_order": list(PANEL_SPLITS),
            "count_definition": "Patients with a positive gene label in each split. Patients may appear under multiple genes.",
            "count_label_format": "training/validation/test, shown to the right of each bar.",
        }
        (output / f"{name}__metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for path in paths:
            print(f"Saved {path}")
        return
    plotted_data = frame.copy()
    if figure_kind == "per-gene":
        plotted_data["lift_display_max"] = lift_max
        plotted_data["lift_estimate_beyond_axis"] = frame.pr_auc_lift.gt(lift_max)
        plotted_data["lift_ci95_high_beyond_axis"] = frame.pr_auc_lift_ci95_high.gt(lift_max)
    plotted_data.to_csv(data_path, index=False)
    metrics = METRICS if figure_kind == "table" else ("roc_auc", "pr_auc_lift")
    sources = [source] if isinstance(source, Path) else list(dict.fromkeys(source))
    metadata = {
        "figure_kind": figure_kind, "source_csvs": [str(path) for path in sources],
        "source_sha256": {str(path): file_hash(path) for path in sources},
        "figures": [p.name for p in paths], "plotted_data": data_path.name,
        "split": str(frame["split"].iloc[0]), "cohort": str(frame.cohort.iloc[0]),
        "metrics": list(metrics), "confidence_interval_columns": "<metric>_ci95_low and <metric>_ci95_high",
        "confidence_intervals": "Existing pointwise 95% endpoints; not recomputed or adjusted.",
        "lift_definition": "Non-interpolated average precision divided by prevalence in this exact evaluation sample.",
        "notes": interval_note(frame, metrics),
    }
    if figure_kind == "table":
        metadata["auroc_display_limits"] = [0.45, 0.70]
        metadata["lift_display_limits"] = [0, lift_max]
        metadata["lift_overflow_marker"] = "Upward triangle when estimate or upper 95% CI exceeds the display limit; original values retained."
    if figure_kind == "per-gene":
        metadata["gene_order_by_history"] = {
            period: frame.loc[frame.history_period.eq(period)].sort_values("gene_order").gene.tolist()
            for period in PERIODS
        }
        metadata["lift_display_limits"] = [0, lift_max]
        metadata["lift_overflow_marker"] = "Right arrow when estimate or upper 95% CI exceeds the display limit; original values retained."
    if figure_kind == "brca-comparison":
        metadata["lift_display_limits"] = [0, lift_max]
        metadata["lift_overflow_marker"] = "Upward triangle when estimate or upper 95% CI exceeds the display limit; original values retained."
    (output / f"{name}__metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for path in paths:
        print(f"Saved {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-output-dir", required=True, type=Path)
    parser.add_argument("--brca-results-dir", type=Path,
                        help="BRCA1/BRCA2-only model output root containing comparison_per_gene_metrics.csv")
    parser.add_argument("--output-dir", type=Path, help="Default: TRAINING_OUTPUT_DIR/figures/performance")
    parser.add_argument("--comparison-csv", type=Path, help="Default: TRAINING_OUTPUT_DIR/comparison_metrics.csv")
    parser.add_argument("--per-gene-csv", type=Path, help="Combined per-gene CSV containing experiment_id or period for both histories")
    parser.add_argument("--full-per-gene-csv", type=Path, help="Override the full-history baseline per_gene_metrics.csv")
    parser.add_argument("--pre-per-gene-csv", type=Path, help="Override the pre-malignancy baseline per_gene_metrics.csv")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--cohorts", nargs="+", choices=("cancer", "non_cancer"), default=["cancer", "non_cancer"])
    parser.add_argument("--figures", nargs="+", choices=("table", "per-gene", "brca-comparison", "gene-panel"),
                        default=None)
    parser.add_argument("--gene-counts-csv", type=Path,
                        help="Override the default TRAINING_OUTPUT_DIR/split_gene_counts.csv")
    parser.add_argument("--gene-panel-order", choices=("total", "alphabetical", "input"), default="total",
                        help="Gene panel ordering (default: decreasing total carrier count)")
    parser.add_argument("--genes", nargs="+", help="Optional gene subset, in the exact supplied order")
    parser.add_argument("--gene-order", choices=("auroc", "alphabetical", "input"), default="auroc",
                        help="Order genes separately within each history row (default: decreasing AUROC)")
    parser.add_argument("--lift-max", "--gene-lift-max", dest="lift_max", type=float, default=20.0,
                        help="Maximum AUPRC lift for Figures 2 and 3A (default: 20x; Figure 1 is capped at 2x)")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    args.figures_default = args.figures is None
    if args.figures_default:
        args.figures = ["table", "per-gene", "brca-comparison", "gene-panel"]
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    if not np.isfinite(args.lift_max) or args.lift_max <= 0:
        parser.error("--lift-max must be finite and positive")
    for field in ("cohorts", "figures", "formats"):
        setattr(args, field, list(dict.fromkeys(getattr(args, field))))
    if "brca-comparison" in args.figures and args.brca_results_dir is None:
        parser.error("--brca-results-dir is required when generating the BRCA comparison plot")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.training_output_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else root / "figures" / "performance"
    comparison = args.comparison_csv.expanduser().resolve() if args.comparison_csv else root / "comparison_metrics.csv"
    needs_comparison = any(kind in args.figures for kind in ("table", "per-gene", "brca-comparison"))
    comparison_frame = read_csv(comparison) if needs_comparison else None
    jobs = []
    gene_sources, gene_tables = {}, {}
    if "table" in args.figures:
        for cohort in args.cohorts:
            jobs.append(("table", table_rows(comparison_frame, args.split, cohort, comparison), comparison, cohort))
    if "per-gene" in args.figures or "brca-comparison" in args.figures:
        for period, override in zip(PERIODS, (args.full_per_gene_csv, args.pre_per_gene_csv)):
            combined = False
            if override:
                path = override.expanduser().resolve()
            elif args.per_gene_csv:
                path = args.per_gene_csv.expanduser().resolve()
                combined = True
            else:
                path = root / period / BASELINE / "per_gene_metrics.csv"
                if not path.is_file():
                    path = root / "comparison_per_gene_metrics.csv"
                    combined = True
            table = read_csv(path)
            if combined and not {"experiment_id", "period"}.intersection(table.columns):
                raise ValueError(f"{path}: a combined per-gene CSV needs experiment_id or period. "
                                 "Use --full-per-gene-csv and --pre-per-gene-csv for individual files.")
            gene_sources[period], gene_tables[period] = path, table
        brca_per_gene_path = None
        brca_per_gene_frame = None
        if "brca-comparison" in args.figures:
            brca_root = args.brca_results_dir.expanduser().resolve()
            brca_per_gene_path = brca_root / "comparison_per_gene_metrics.csv"
            brca_per_gene_frame = read_csv(brca_per_gene_path)
        for cohort in args.cohorts:
            paired = paired_gene_rows(gene_tables, gene_sources, args.split, cohort, args.genes,
                                      args.gene_order, comparison_frame, comparison)
            if "per-gene" in args.figures:
                jobs.append(("per-gene", paired, list(gene_sources.values()), cohort))
            if "brca-comparison" in args.figures:
                brca_panel_rows = paired_gene_rows(
                    gene_tables, gene_sources, args.split, cohort, ["BRCA1", "BRCA2"],
                    "input", comparison_frame, comparison,
                )
                brca_rows = brca_comparison_rows(brca_panel_rows, brca_per_gene_frame, args.split,
                                                 cohort, brca_per_gene_path)
                sources = [*gene_sources.values(), brca_per_gene_path]
                jobs.append(("brca-comparison", brca_rows, sources, cohort))
    if "gene-panel" in args.figures:
        if args.gene_counts_csv:
            panel_path = args.gene_counts_csv.expanduser().resolve()
        else:
            panel_path = root / "split_gene_counts.csv"
        panel_table = read_csv(panel_path) if panel_path.is_file() else None
        try:
            if panel_table is None:
                raise MissingPanelCounts(f"Gene count CSV not found at {panel_path}. "
                                         "Expected TRAINING_OUTPUT_DIR/split_gene_counts.csv.")
            panel = gene_panel_counts(panel_table, panel_path, args.genes, args.gene_panel_order)
            jobs.append(("gene-panel", panel, panel_path, "cancer"))
        except MissingPanelCounts as exc:
            if not args.figures_default or args.gene_counts_csv:
                raise
            print(f"Gene panel skipped. {exc}", file=sys.stderr)
    # Validate every requested figure before creating any output.
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(
        style="whitegrid",
        context="paper",
        font_scale=1.12,
        font="DejaVu Sans",
        palette="colorblind",
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": "#F7F9FC",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.75,
            "axes.labelcolor": "#344054",
            "xtick.color": "#475467",
            "ytick.color": "#475467",
            "grid.color": "white",
            "grid.linewidth": 1.15,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        },
    )
    sns.set_palette(SEABORN_COLORS)
    for kind, frame, path, cohort in jobs:
        if kind == "table":
            fig = table_figure(frame, args.split, cohort, lift_max=TABLE_LIFT_MAX)
            figure_lift_max = TABLE_LIFT_MAX
            name = f"figure1_table_performance__{args.split}__{cohort}"
        elif kind == "per-gene":
            fig = gene_figure(frame, args.split, cohort, lift_max=args.lift_max)
            figure_lift_max = args.lift_max
            name = f"figure2_per_gene__full_and_pre_malignancy_baselines__{args.split}__{cohort}"
        elif kind == "gene-panel":
            fig = gene_panel_figure(frame)
            figure_lift_max = args.lift_max
            name = "figure1b_gene_panel__cancer__full_history"
        else:
            fig = brca_comparison_figure(frame, args.split, cohort, lift_max=args.lift_max)
            figure_lift_max = args.lift_max
            name = f"figure3a_brca1_brca2_model_comparison__{args.split}__{cohort}"
        save_figure(fig, frame, name, path, output, args.formats, args.dpi, kind, lift_max=figure_lift_max)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2)
