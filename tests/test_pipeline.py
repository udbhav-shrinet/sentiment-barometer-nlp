"""
Unit & Sanity Verification Tests for Sentiment Barometer NLP Modules.
"""

import numpy as np
import pandas as pd

from src.enrichment import (
    clean_news_title,
    detect_script,
    extract_prob_dict,
    compute_derived_probability_metrics,
    compute_lexical_features,
    cluster_syndication,
)
from src.analytics import bootstrap_ci, summarize_group
from src.evaluation import assign_batches
from src.finetune import mcnemar_exact_pvalue
from src.drift_monitor import compute_psi, compute_categorical_psi


def test_clean_news_title():
    raw = "Tata Power launches major grid modernization project - Sambad English"
    assert clean_news_title(raw) == "Tata Power launches major grid modernization project"
    # Long trailing string not stripped
    long_tail = "Title - This is a very long sentence that exceeds six words in length definitely"
    assert clean_news_title(long_tail) == long_tail


def test_detect_script():
    assert detect_script("Tata Power inaugurates 500MW solar park") == "Latin"
    assert detect_script("टाटा पावर ने नई बिजली परियोजना शुरू की") == "Devanagari"
    assert detect_script("ଟାଟା ପାୱାର ନୂତନ ବିଦ୍ୟୁତ ପ୍ରକଳ୍ପ ଆରମ୍ଭ କଲା") == "Odia"


def test_extract_prob_dict():
    sample_scores = [
        {"label": "LABEL_0", "score": 0.1},
        {"label": "LABEL_1", "score": 0.3},
        {"label": "LABEL_2", "score": 0.6},
    ]
    d = extract_prob_dict(sample_scores)
    assert abs(sum(d.values()) - 1.0) < 1e-5
    assert abs(d["POS"] - 0.6) < 1e-5
    assert abs(d["NEU"] - 0.3) < 1e-5
    assert abs(d["NEG"] - 0.1) < 1e-5


def test_derived_probability_metrics():
    pos = np.array([0.8, 0.34, 0.1])
    neu = np.array([0.15, 0.33, 0.1])
    neg = np.array([0.05, 0.33, 0.8])
    metrics = compute_derived_probability_metrics(pos, neu, neg)

    # Polarity
    assert np.allclose(metrics["Net_Sentiment_Polarity"], [0.75, 0.01, -0.7])
    # Entropy normalized between 0 and 1
    assert np.all(metrics["Entropy_Norm"] >= 0.0)
    assert np.all(metrics["Entropy_Norm"] <= 1.0)
    # High entropy on near uniform distribution
    assert metrics["Entropy_Norm"][1] > 0.95
    # Ambiguity flag: near uniform has margin ~0.01 < 0.15
    assert metrics["Is_Ambiguous"][1] == True
    assert metrics["Is_Ambiguous"][0] == False


def test_lexical_features():
    df = pd.DataFrame({
        "Clean_Headline": [
            "Massive electrocution incident kills 2 in Odisha wire snap!",
            "TPCODL invests 1500 crore in smart meter infrastructure project",
        ]
    })
    res = compute_lexical_features(df)
    assert res["Theme_Safety_Shock"].iloc[0] == True
    assert res["Theme_Safety_Shock"].iloc[1] == False
    assert res["Theme_Billing_Tariff"].iloc[1] == True
    assert res["Has_Numeric_Financial"].iloc[1] == True
    assert res["Punct_Intensity"].iloc[0] > 0.0


def test_cluster_syndication():
    df = pd.DataFrame({
        "Clean_Headline": [
            "Odisha signs MoU for 1000MW renewable solar park in Ganjam",
            "Odisha signs MoU for 1000MW renewable solar park in Ganjam district",
            "Power outage hits Cuttack hospital for 6 hours",
        ]
    })
    clustered = cluster_syndication(df, sim_threshold=0.70)
    assert clustered["Story_Cluster_ID"].iloc[0] == clustered["Story_Cluster_ID"].iloc[1]
    assert clustered["Story_Cluster_ID"].iloc[0] != clustered["Story_Cluster_ID"].iloc[2]
    assert clustered["Is_Unique_Story"].sum() == 2


def test_bootstrap_ci():
    arr = np.array([0.5, 0.6, 0.55, 0.65, 0.52, 0.58])
    lo, hi = bootstrap_ci(arr, n_boot=200)
    assert lo <= np.mean(arr) <= hi


def test_psi_metric():
    ref = np.random.normal(0, 1, 1000)
    same = np.random.normal(0, 1, 1000)
    shifted = np.random.normal(2, 1, 1000)

    psi_stable = compute_psi(ref, same)
    psi_shifted = compute_psi(ref, shifted)

    assert psi_stable < 0.10
    assert psi_shifted > 0.25


def test_mcnemar_exact_pvalue():
    y_true = np.array(["POS", "POS", "NEG", "NEU", "POS"])
    pred_base = np.array(["POS", "NEG", "NEG", "NEU", "NEG"]) # 2 wrong (idx 1, 4)
    pred_ft = np.array(["POS", "POS", "NEG", "NEU", "POS"])   # 0 wrong

    pval, b, c = mcnemar_exact_pvalue(y_true, pred_base, pred_ft)
    assert b == 0
    assert c == 2
    assert pval == 0.5  # 2 trials, 0 successes on p=0.5
