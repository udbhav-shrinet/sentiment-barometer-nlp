"""
Part 1: Granular Multi-Lingual NLP Enrichment & Deduplication.
"""

import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    CLASSES,
    LABEL_NORMALIZER,
    AMBIGUITY_MARGIN_THRESHOLD,
    TFIDF_SIM_THRESHOLD,
    TFIDF_MAX_FEATURES,
    TFIDF_CHUNK_SIZE,
    INFERENCE_BATCH_SIZE,
    CHECKPOINT_EVERY,
    CKPT_DIR,
)


def clean_news_title(title: str) -> str:
    """Strips trailing ' - Publisher' artifact commonly found in Google News RSS titles."""
    if pd.isna(title):
        return ""
    text = str(title).strip()
    parts = text.rsplit(" - ", 1)
    if len(parts) == 2 and len(parts[1].split()) <= 6:
        return parts[0].strip()
    return text


def detect_script(text: str) -> str:
    """Detects primary Unicode script in text (Devanagari, Odia, Latin)."""
    if not text:
        return "Unknown"
    devanagari = len(re.findall(r"[\u0900-\u097F]", text))
    odia = len(re.findall(r"[\u0B00-\u0B7F]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    counts = {"Devanagari": devanagari, "Odia": odia, "Latin": latin}
    best_script, best_count = max(counts.items(), key=lambda x: x[1])
    return best_script if best_count > 0 else "Latin"


def extract_prob_dict(score_list: list) -> dict:
    """Normalizes Hugging Face pipeline output scores into canonical POS, NEU, NEG probabilities."""
    probs = {"POS": 0.0, "NEU": 0.0, "NEG": 0.0}
    for item in score_list:
        lbl = item.get("label", "").upper()
        norm = LABEL_NORMALIZER.get(lbl, lbl)
        if norm in probs:
            probs[norm] = float(item.get("score", 0.0))
    total = sum(probs.values())
    if total > 0:
        probs = {k: v / total for k, v in probs.items()}
    return probs


def compute_derived_probability_metrics(
    prob_pos: np.ndarray, prob_neu: np.ndarray, prob_neg: np.ndarray
) -> dict:
    """
    Computes mathematically rigorous metrics:
    - Net Sentiment Polarity: P(POS) - P(NEG) in [-1.0, +1.0]
    - Normalized Shannon Entropy: -sum(p * ln(p)) / ln(3) in [0.0, 1.0]
    - Confidence Margin: p_(1) - p_(2)
    - Ambiguity Flag: Margin < AMBIGUITY_MARGIN_THRESHOLD
    """
    probs_matrix = np.vstack([prob_pos, prob_neu, prob_neg]).T
    class_names = np.array(CLASSES)
    argmax_idx = np.argmax(probs_matrix, axis=1)
    sorted_probs = np.sort(probs_matrix, axis=1)

    eps = 1e-12
    clipped_probs = np.clip(probs_matrix, eps, 1.0)
    entropy_raw = -np.sum(probs_matrix * np.log(clipped_probs), axis=1)
    entropy_norm = entropy_raw / np.log(3.0)
    conf_margin = sorted_probs[:, -1] - sorted_probs[:, -2]

    return {
        "Net_Sentiment_Polarity": np.round(prob_pos - prob_neg, 6),
        "Sentiment_Class": class_names[argmax_idx],
        "Sentiment_Score": np.round(sorted_probs[:, -1], 6),
        "Entropy_Norm": np.round(entropy_norm, 6),
        "Confidence_Margin": np.round(conf_margin, 6),
        "Is_Ambiguous": conf_margin < AMBIGUITY_MARGIN_THRESHOLD,
    }


def compute_lexical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts lexical complexity, sensationalism indicators, and domain themes."""
    out = df.copy()
    titles = out["Clean_Headline"].fillna("").astype(str)
    char_len = titles.str.len()
    words_list = titles.str.split()
    word_count = words_list.str.len()

    # Type-Token Ratio (unique words / total words)
    ttr = [
        len(set(w.lower() for w in wl)) / len(wl) if len(wl) > 0 else 0.0
        for wl in words_list
    ]

    # Punctuation & Uppercase intensity
    punct_count = titles.str.count(r"[!?'\"“”‘’]")
    punct_intensity = np.where(char_len > 0, punct_count / char_len, 0.0)
    upper_chars = titles.apply(lambda s: sum(1 for c in s if c.isupper()))
    alpha_chars = titles.apply(lambda s: sum(1 for c in s if c.isalpha()))
    caps_ratio = np.where(alpha_chars > 0, upper_chars / alpha_chars, 0.0)

    # Financial / Energy unit flags
    has_numeric_unit = titles.str.contains(
        r"(?:\$|₹|rs\.?|inr|usd|mw|kw|gw|kwh|%|crore|lakh|million|billion|\d+)",
        case=False,
        regex=True,
    )

    out["Title_Chars"] = char_len
    out["Title_Words"] = word_count
    out["Lexical_TTR"] = np.round(ttr, 4)
    out["Punct_Intensity"] = np.round(punct_intensity, 4)
    out["Caps_Ratio"] = np.round(caps_ratio, 4)
    out["Has_Numeric_Financial"] = has_numeric_unit

    # Domain-specific theme flags (Power, Grid, Solar, Tariff, Infrastructure)
    low = titles.str.lower()
    out["Theme_Safety_Shock"] = low.str.contains(
        r"electrocution|electric shock|live wire|wire snap|open wire|short circuit|fire|fatal|dies|killed",
        regex=True,
    )
    out["Theme_Outage_Grid"] = low.str.contains(
        r"outage|power cut|blackout|load shedding|transformer|tripping|substation|grid failure|supply disruption",
        regex=True,
    )
    out["Theme_Solar_Renewables"] = low.str.contains(
        r"solar|rooftop|renewable|clean energy|pm surya|green energy|carbon|ev |battery",
        regex=True,
    )
    out["Theme_Billing_Tariff"] = low.str.contains(
        r"bill|tariff|smart meter|metre|arrears|subsidy|discom|tpcodl|tpnodl|tpsodl|tpwodl|oerc",
        regex=True,
    )
    out["Theme_Infra_Invest"] = low.str.contains(
        r"investment|crore|project|mou|capacity|infrastructure|modernization|upgrade|tata power",
        regex=True,
    )
    return out


def cluster_syndication(
    df: pd.DataFrame,
    sim_threshold: float = TFIDF_SIM_THRESHOLD,
    max_features: int = TFIDF_MAX_FEATURES,
    chunk_size: int = TFIDF_CHUNK_SIZE,
) -> pd.DataFrame:
    """
    Clusters syndicated wire duplicate headlines via TF-IDF (1,2) grams and cosine similarity.
    shortcut: greedy chunked clustering; when scaling > 500k rows, upgrade to FAISS HNSW or MinHash LSH.
    """
    out = df.copy()
    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=max_features, stop_words="english"
    )
    tfidf_mat = vec.fit_transform(out["Clean_Headline"].fillna(""))

    n_docs = tfidf_mat.shape[0]
    cluster_ids = np.full(n_docs, -1, dtype=np.int32)
    next_cluster = 0

    for start in tqdm(range(0, n_docs, chunk_size), desc="Syndication Clustering"):
        end = min(start + chunk_size, n_docs)
        sim_block = cosine_similarity(tfidf_mat[start:end], tfidf_mat[:end])
        for local_i in range(end - start):
            global_i = start + local_i
            if cluster_ids[global_i] != -1:
                continue
            matches = np.where(sim_block[local_i] >= sim_threshold)[0]
            existing = cluster_ids[matches]
            assigned = existing[existing != -1]
            if len(assigned) > 0:
                cid = assigned[0]
            else:
                cid = next_cluster
                next_cluster += 1
            cluster_ids[matches] = cid

    out["Story_Cluster_ID"] = cluster_ids
    cluster_counts = out["Story_Cluster_ID"].value_counts()
    out["Syndication_Count"] = out["Story_Cluster_ID"].map(cluster_counts)
    out["Is_Unique_Story"] = ~out.duplicated(subset=["Story_Cluster_ID"], keep="first")
    return out
