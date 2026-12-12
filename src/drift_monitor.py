"""
Part 3: Multi-Layer MLOps Drift Monitoring (PSI, KS-Holm, Domain-AUC, MMD^2).
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

from src.config import (
    RANDOM_SEED,
    PSI_WARN,
    PSI_ALERT,
    KS_ALPHA,
    AUC_DROP_ALERT,
    EMB_DOMAIN_AUC_WARN,
    EMB_DOMAIN_AUC_ALERT,
    MIN_GOLD_PER_BATCH,
)


def compute_psi(ref_arr: np.ndarray, new_arr: np.ndarray, bins: int = 10) -> float:
    """Computes Population Stability Index (PSI) across numeric features."""
    ref_arr = np.asarray(ref_arr, dtype=float)
    new_arr = np.asarray(new_arr, dtype=float)
    ref_arr = ref_arr[~np.isnan(ref_arr)]
    new_arr = new_arr[~np.isnan(new_arr)]
    if len(ref_arr) < 5 or len(new_arr) < 5:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(ref_arr, quantiles))
    if len(bin_edges) < 3:
        return 0.0
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_arr, bins=bin_edges)
    new_counts, _ = np.histogram(new_arr, bins=bin_edges)
    ref_pct = np.clip(ref_counts / len(ref_arr), 1e-6, 1.0)
    new_pct = np.clip(new_counts / len(new_arr), 1e-6, 1.0)
    return float(np.sum((new_pct - ref_pct) * np.log(new_pct / ref_pct)))


def compute_categorical_psi(ref_series: pd.Series, new_series: pd.Series) -> float:
    """Computes PSI across discrete category distributions."""
    ref_s = ref_series.fillna("Unknown").astype(str)
    new_s = new_series.fillna("Unknown").astype(str)
    cats = sorted(set(ref_s.unique()).union(set(new_s.unique())))
    ref_p = np.array([(ref_s == c).mean() for c in cats])
    new_p = np.array([(new_s == c).mean() for c in cats])
    ref_p = np.clip(ref_p, 1e-6, 1.0)
    new_p = np.clip(new_p, 1e-6, 1.0)
    return float(np.sum((new_p - ref_p) * np.log(new_p / ref_p)))


def compute_embedding_drift(
    ref_emb: np.ndarray, new_emb: np.ndarray, seed: int = RANDOM_SEED
) -> tuple:
    """
    Computes multivariate semantic embedding drift:
    1. Domain-Classifier ROC-AUC (3-fold CV Logistic Regression separating Ref vs New)
       0.50 = no drift, >= 0.70 = alert.
    2. Linear-kernel MMD^2 proxy.
    """
    if len(ref_emb) < 15 or len(new_emb) < 15:
        return 0.50, 0.0
    rng = np.random.default_rng(seed)
    n_cap = min(len(ref_emb), len(new_emb), 600)
    r_sub = ref_emb[rng.choice(len(ref_emb), size=n_cap, replace=False)]
    n_sub = new_emb[rng.choice(len(new_emb), size=n_cap, replace=False)]

    X = np.vstack([r_sub, n_sub])
    y = np.array([0] * n_cap + [1] * n_cap)
    sss = StratifiedShuffleSplit(n_splits=3, test_size=0.30, random_state=seed)
    aucs = []
    for tr, te in sss.split(X, y):
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(X[tr], y[tr])
        preds = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], preds))
    domain_auc = float(np.mean(aucs))

    mmd2 = float(np.sum((r_sub.mean(axis=0) - n_sub.mean(axis=0)) ** 2))
    return domain_auc, mmd2


def _no_grad_wrapper(fn):
    if torch is not None:
        return torch.no_grad()(fn)
    return fn


@_no_grad_wrapper
def encode_texts_mean_pool(
    texts: list, tokenizer, model, device: str = "cpu", batch_size: int = 128
) -> np.ndarray:
    """Generates L2-normalized mean-pooled sentence embeddings."""
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        out = model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        summed = torch.sum(out.last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        emb = torch.nn.functional.normalize(summed / counts, p=2, dim=1)
        all_embs.append(emb.cpu().numpy())
    return np.vstack(all_embs) if all_embs else np.zeros((0, 384))


def monitor_new_batch(
    new_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    ref_embeddings: np.ndarray,
    new_embeddings: np.ndarray,
    batch_name: str = "NEW_BATCH",
    ref_macro_auc: float = None,
    new_macro_auc: float = None,
) -> pd.DataFrame:
    """
    Multi-layer production drift monitor:
    - Univariate Continuous: PSI + KS test with Holm-Bonferroni correction
    - Categorical Composition: PSI + Chi-square test
    - Multivariate Semantic: Domain-Classifier ROC-AUC + MMD^2
    - Model Performance: Macro-AUC degradation check (>= 0.05 drop)
    """
    metric_rows = []
    reasons = []

    # 1. Continuous univariate features
    cont_cols = ["Net_Sentiment_Polarity", "Entropy_Norm", "Confidence_Margin", "Title_Words"]
    ks_pvals = []
    temp_cont = []
    for col in cont_cols:
        if col in ref_df.columns and col in new_df.columns:
            psi_v = compute_psi(ref_df[col].values, new_df[col].values)
            ks_stat, ks_p = stats.ks_2samp(ref_df[col].dropna().values, new_df[col].dropna().values)
            ks_pvals.append(float(ks_p))
            temp_cont.append((col, psi_v, float(ks_stat), float(ks_p)))

    # Holm-Bonferroni correction
    order = np.argsort(ks_pvals)
    holm_adjusted = np.empty(len(ks_pvals))
    for rank, idx in enumerate(order):
        holm_adjusted[idx] = min(1.0, ks_pvals[idx] * (len(ks_pvals) - rank))

    for (col, psi_v, ks_stat, ks_p), adj_p in zip(temp_cont, holm_adjusted):
        status = "OK"
        if psi_v >= PSI_ALERT or adj_p < KS_ALPHA:
            status = "ALERT" if psi_v >= PSI_ALERT else "WARN"
        elif psi_v >= PSI_WARN:
            status = "WARN"
        if status == "ALERT":
            reasons.append(f"{col} PSI={psi_v:.3f} (ALERT)")
        metric_rows.append({
            "batch_id": str(batch_name),
            "feature": col,
            "feature_type": "Continuous",
            "PSI": round(psi_v, 4),
            "KS_or_Chi2_Stat": round(ks_stat, 4),
            "PValue_Holm": round(float(adj_p), 6),
            "Domain_AUC": np.nan,
            "MMD2": np.nan,
            "Status": status,
        })

    # 2. Categorical features
    cat_cols = ["Sentiment_Class", "Script", "Category", "Source"]
    for col in cat_cols:
        if col in ref_df.columns and col in new_df.columns:
            psi_c = compute_categorical_psi(ref_df[col], new_df[col])
            r_counts = ref_df[col].fillna("Unknown").value_counts()
            n_counts = new_df[col].fillna("Unknown").value_counts()
            all_cats = sorted(set(r_counts.index).union(set(n_counts.index)))
            table = np.vstack([
                [r_counts.get(c, 0) for c in all_cats],
                [n_counts.get(c, 0) for c in all_cats],
            ])
            chi2_v, chi2_p, _, _ = stats.chi2_contingency(table) if table.shape[1] > 1 else (0.0, 1.0, 0, None)
            status = "ALERT" if psi_c >= PSI_ALERT else ("WARN" if psi_c >= PSI_WARN else "OK")
            if status == "ALERT":
                reasons.append(f"{col} share PSI={psi_c:.3f} (ALERT)")
            metric_rows.append({
                "batch_id": str(batch_name),
                "feature": col,
                "feature_type": "Categorical",
                "PSI": round(psi_c, 4),
                "KS_or_Chi2_Stat": round(float(chi2_v), 4),
                "PValue_Holm": round(float(chi2_p), 6),
                "Domain_AUC": np.nan,
                "MMD2": np.nan,
                "Status": status,
            })

    # 3. Embedding drift
    dom_auc, mmd2 = compute_embedding_drift(ref_embeddings, new_embeddings)
    emb_status = "ALERT" if dom_auc >= EMB_DOMAIN_AUC_ALERT else ("WARN" if dom_auc >= EMB_DOMAIN_AUC_WARN else "OK")
    if emb_status == "ALERT":
        reasons.append(f"Embedding Domain-AUC={dom_auc:.3f} (semantic shift)")
    metric_rows.append({
        "batch_id": str(batch_name),
        "feature": "Clean_Headline_Embedding",
        "feature_type": "Embedding",
        "PSI": np.nan,
        "KS_or_Chi2_Stat": np.nan,
        "PValue_Holm": np.nan,
        "Domain_AUC": round(dom_auc, 4),
        "MMD2": round(mmd2, 6),
        "Status": emb_status,
    })

    # 4. Performance drift
    if ref_macro_auc is not None and new_macro_auc is not None:
        drop = ref_macro_auc - new_macro_auc
        perf_status = "ALERT" if drop >= AUC_DROP_ALERT else "OK"
        if perf_status == "ALERT":
            reasons.append(f"Macro-AUC dropped by {drop:.3f} vs reference")
        metric_rows.append({
            "batch_id": str(batch_name),
            "feature": "Gold_Macro_AUC_Drop",
            "feature_type": "Performance",
            "PSI": np.nan,
            "KS_or_Chi2_Stat": round(drop, 4),
            "PValue_Holm": np.nan,
            "Domain_AUC": np.nan,
            "MMD2": np.nan,
            "Status": perf_status,
        })

    report_df = pd.DataFrame(metric_rows)
    report_df["Retrain_Recommended"] = len(reasons) > 0
    report_df["Retrain_Reasons"] = "; ".join(reasons) if reasons else "None (Within thresholds)"
    return report_df
