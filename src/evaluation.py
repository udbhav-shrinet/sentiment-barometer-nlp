"""
Part 3: Non-Circular Gold Evaluation, Multi-Class ROC/AUC & Reference Batch Selection.
"""

import os
import warnings
import numpy as np
import pandas as pd
try:
    from openpyxl.styles import PatternFill, Font, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    CLASSES,
    VALID_LABELS,
    RANDOM_SEED,
    GOLD_SAMPLE_SIZE,
    BOOTSTRAP_REPS,
    MIN_GOLD_PER_BATCH,
)


def build_stratified_gold_template(
    df: pd.DataFrame,
    output_path: str = "gold_labelling_template.xlsx",
    sample_size: int = GOLD_SAMPLE_SIZE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Constructs a blind stratified sample of unique stories:
    - 30% oversampled from the bottom quartile of Confidence_Margin (uncertain/ambiguous cases)
    - 70% stratified across Script x Category x Sentiment_Class
    - Hides model predictions in the exported file to prevent annotator anchoring bias
    - Embeds Excel data validation dropdowns (POS, NEU, NEG)
    """
    pool = df[(df.get("Is_Unique_Story", True) == True)].copy()
    if len(pool) == 0:
        raise ValueError("No unique stories found to sample.")

    sample_size = min(sample_size, len(pool))
    n_uncertain = int(round(sample_size * 0.30))

    # 1. Over-sample bottom-quartile Confidence_Margin stories
    uncertain_cutoff = pool["Confidence_Margin"].quantile(0.25)
    uncertain_pool = pool[pool["Confidence_Margin"] <= uncertain_cutoff]
    uncertain_sample = uncertain_pool.sample(
        n=min(n_uncertain, len(uncertain_pool)), random_state=seed
    )

    # 2. Stratified sample from remaining pool
    remaining_pool = pool.drop(index=uncertain_sample.index)
    remaining_pool["strata"] = (
        remaining_pool["Script"].astype(str) + "__" +
        remaining_pool.get("Category", "Unknown").fillna("Unknown").astype(str) + "__" +
        remaining_pool.get("Sentiment_Class", "NEU").astype(str)
    )

    strata_counts = remaining_pool["strata"].value_counts()
    rare_strata = strata_counts[strata_counts < 2].index
    remaining_pool.loc[remaining_pool["strata"].isin(rare_strata), "strata"] = "RARE_STRATUM"

    need_more = sample_size - len(uncertain_sample)
    if need_more > 0 and len(remaining_pool) > 0:
        if need_more >= len(remaining_pool):
            strat_sample = remaining_pool
        else:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=need_more, random_state=seed)
            try:
                idx_take, _ = next(sss.split(remaining_pool, remaining_pool["strata"]))
                strat_sample = remaining_pool.iloc[idx_take]
            except ValueError:
                strat_sample = remaining_pool.sample(n=need_more, random_state=seed)
    else:
        strat_sample = remaining_pool.iloc[0:0]

    gold_sample = pd.concat([uncertain_sample, strat_sample], ignore_index=True)
    gold_sample = gold_sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    export_df = pd.DataFrame({
        "row_id": gold_sample["row_id"].astype(int),
        "Clean_Headline": gold_sample["Clean_Headline"],
        "Script": gold_sample["Script"],
        "Source": gold_sample.get("Source", "").fillna(""),
        "human_label": "",
        "notes": "",
    })

    if not OPENPYXL_AVAILABLE:
        raise ImportError("openpyxl is required to generate formatted Excel gold templates. Please install openpyxl.")

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        export_df.to_excel(writer, sheet_name="Gold_Labels", index=False)
        ws = writer.sheets["Gold_Labels"]

        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for col_idx in range(1, 7):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")

        ws.column_dimensions["A"].width = 12
        ws.column_dimensions["B"].width = 75
        ws.column_dimensions["C"].width = 14
        ws.column_dimensions["D"].width = 24
        ws.column_dimensions["E"].width = 16
        ws.column_dimensions["F"].width = 32
        ws.freeze_panes = "A2"

        dv = DataValidation(type="list", formula1='"POS,NEU,NEG"', allow_blank=True)
        dv.error = "Please select POS, NEU, or NEG."
        dv.errorTitle = "Invalid Sentiment Label"
        ws.add_data_validation(dv)
        dv.add(f"E2:E{len(export_df) + 1}")

    return export_df


def assign_batches(
    df: pd.DataFrame,
    mode: str = "rows",
    rows_per_batch: int = 2000,
    n_batches: int = 10,
    batch_by: str = "time",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Assigns sequential or random batch IDs to headlines."""
    work = df.copy()
    if batch_by == "time":
        sort_cols = [c for c in ["Date_Parsed", "row_id"] if c in work.columns]
        work = work.sort_values(sort_cols, ascending=True, na_position="last").reset_index(drop=True)
    elif batch_by == "random":
        work = work.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    else:
        raise ValueError(f"Invalid batch_by='{batch_by}'. Choose 'time' or 'random'.")

    total_n = len(work)
    if mode == "rows":
        if rows_per_batch < 100:
            warnings.warn(f"BATCH_SIZE_ROWS={rows_per_batch} < 100. ROC/AUC estimates may be unstable.")
        work["batch_id"] = np.arange(total_n) // rows_per_batch
    elif mode == "count":
        approx = total_n / max(n_batches, 1)
        if approx < 100:
            warnings.warn(f"N_BATCHES={n_batches} yields only ~{approx:.1f} rows/batch (< 100).")
        splits = np.array_split(np.arange(total_n), min(n_batches, total_n))
        b_ids = np.empty(total_n, dtype=int)
        for bid, idxs in enumerate(splits):
            b_ids[idxs] = bid
        work["batch_id"] = b_ids
    else:
        raise ValueError(f"Invalid mode='{mode}'. Choose 'rows' or 'count'.")

    return work


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = RANDOM_SEED,
) -> tuple:
    """Computes 95% bootstrap confidence intervals for accuracy and macro-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = y_true[idx]
        yp_b = y_pred[idx]
        yprob_b = y_prob[idx]
        accs.append(accuracy_score(yt_b, yp_b))

        present_aucs = []
        for c_i, cname in enumerate(CLASSES):
            bin_t = (yt_b == cname).astype(int)
            if 0 < bin_t.sum() < len(bin_t):
                present_aucs.append(roc_auc_score(bin_t, yprob_b[:, c_i]))
        if len(present_aucs) > 0:
            aucs.append(np.mean(present_aucs))

    acc_ci = (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))) if accs else (np.nan, np.nan)
    auc_ci = (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))) if aucs else (np.nan, np.nan)
    return acc_ci, auc_ci


def evaluate_gold_subset(
    df_sub: pd.DataFrame, batch_label: str = "ALL", model_stratum: str = "ALL"
) -> tuple:
    """Evaluates multi-class OvR ROC curves, AUCs, TPR, FPR, and bootstrap CIs."""
    y_true = df_sub["human_label"].values
    y_pred = df_sub["Sentiment_Class"].values
    y_prob = df_sub[["Prob_POS", "Prob_NEU", "Prob_NEG"]].values

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    per_class_auc = {}
    per_class_tpr = {}
    per_class_fpr = {}
    roc_records = []
    class_weights = []

    for c_i, cname in enumerate(CLASSES):
        bin_true = (y_true == cname).astype(int)
        bin_pred = (y_pred == cname).astype(int)
        pos_count = int(bin_true.sum())
        neg_count = int((1 - bin_true).sum())
        class_weights.append(pos_count)

        tp = int(((bin_true == 1) & (bin_pred == 1)).sum())
        fp = int(((bin_true == 0) & (bin_pred == 1)).sum())
        per_class_tpr[cname] = round(tp / pos_count, 4) if pos_count > 0 else np.nan
        per_class_fpr[cname] = round(fp / neg_count, 4) if neg_count > 0 else np.nan

        if pos_count > 0 and neg_count > 0:
            auc_val = float(roc_auc_score(bin_true, y_prob[:, c_i]))
            per_class_auc[cname] = round(auc_val, 4)
            fpr_arr, tpr_arr, thr_arr = roc_curve(bin_true, y_prob[:, c_i])
            for f_v, t_v, th_v in zip(fpr_arr, tpr_arr, thr_arr):
                roc_records.append({
                    "class": cname,
                    "batch_id": str(batch_label),
                    "model_stratum": model_stratum,
                    "threshold": round(float(th_v), 6) if np.isfinite(th_v) else 1.0,
                    "FPR": round(float(f_v), 6),
                    "TPR": round(float(t_v), 6),
                })
        else:
            per_class_auc[cname] = np.nan

    valid_aucs = [v for v in per_class_auc.values() if not np.isnan(v)]
    macro_auc = float(np.mean(valid_aucs)) if len(valid_aucs) > 0 else np.nan

    valid_w = [(per_class_auc[c], w) for c, w in zip(CLASSES, class_weights) if not np.isnan(per_class_auc[c]) and w > 0]
    weighted_auc = float(sum(a * w for a, w in valid_w) / sum(w for _, w in valid_w)) if valid_w else np.nan

    acc_ci, auc_ci = bootstrap_metric_ci(y_true, y_pred, y_prob)

    metrics_row = {
        "batch_id": str(batch_label),
        "model_stratum": model_stratum,
        "n_gold": int(len(df_sub)),
        "accuracy": round(acc, 4),
        "acc_ci_low": round(acc_ci[0], 4),
        "acc_ci_high": round(acc_ci[1], 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_auc": round(macro_auc, 4) if not np.isnan(macro_auc) else np.nan,
        "auc_ci_low": round(auc_ci[0], 4) if not np.isnan(auc_ci[0]) else np.nan,
        "auc_ci_high": round(auc_ci[1], 4) if not np.isnan(auc_ci[1]) else np.nan,
        "weighted_auc": round(weighted_auc, 4) if not np.isnan(weighted_auc) else np.nan,
        "AUC_POS": per_class_auc["POS"],
        "AUC_NEU": per_class_auc["NEU"],
        "AUC_NEG": per_class_auc["NEG"],
        "TPR_POS_argmax": per_class_tpr["POS"],
        "FPR_POS_argmax": per_class_fpr["POS"],
        "TPR_NEU_argmax": per_class_tpr["NEU"],
        "FPR_NEU_argmax": per_class_fpr["NEU"],
        "TPR_NEG_argmax": per_class_tpr["NEG"],
        "FPR_NEG_argmax": per_class_fpr["NEG"],
    }
    return metrics_row, pd.DataFrame(roc_records)


def select_reference_batch(batch_metrics_df: pd.DataFrame, default_batch_id: int = 0) -> int:
    """
    Ranks candidate batches by the 95% CI lower bound of macro-AUC (auc_ci_low)
    to avoid the winner's curse, selecting the most robust batch as drift baseline.
    """
    cand = batch_metrics_df[~batch_metrics_df["batch_id"].isin(["POOLED"])].dropna(subset=["auc_ci_low"]).copy()
    if len(cand) == 0:
        return default_batch_id
    cand = cand.sort_values(by=["auc_ci_low", "macro_auc"], ascending=[False, False]).reset_index(drop=True)
    return int(cand.loc[0, "batch_id"])
