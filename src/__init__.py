"""
Sentiment Barometer NLP & Drift Monitoring Library.
"""

from src.config import (
    CLASSES,
    VALID_LABELS,
    RANDOM_SEED,
    TORCH_DEVICE,
    EN_SENT_MODEL,
    MULTI_SENT_MODEL,
    EMOTION_MODEL,
    EMB_ENCODER_NAME,
)
from src.enrichment import (
    clean_news_title,
    detect_script,
    extract_prob_dict,
    compute_derived_probability_metrics,
    compute_lexical_features,
    cluster_syndication,
)
from src.analytics import (
    bootstrap_ci,
    summarize_group,
    compute_temporal_surges,
    triangulate_field_surveys,
)
from src.evaluation import (
    build_stratified_gold_template,
    assign_batches,
    bootstrap_metric_ci,
    evaluate_gold_subset,
    select_reference_batch,
)
from src.finetune import (
    mcnemar_exact_pvalue,
    finetune_language_model,
    export_active_learning_sample,
)
from src.drift_monitor import (
    compute_psi,
    compute_categorical_psi,
    compute_embedding_drift,
    encode_texts_mean_pool,
    monitor_new_batch,
)

__all__ = [
    "clean_news_title",
    "detect_script",
    "extract_prob_dict",
    "compute_derived_probability_metrics",
    "compute_lexical_features",
    "cluster_syndication",
    "bootstrap_ci",
    "summarize_group",
    "compute_temporal_surges",
    "triangulate_field_surveys",
    "build_stratified_gold_template",
    "assign_batches",
    "bootstrap_metric_ci",
    "evaluate_gold_subset",
    "select_reference_batch",
    "mcnemar_exact_pvalue",
    "finetune_language_model",
    "export_active_learning_sample",
    "compute_psi",
    "compute_categorical_psi",
    "compute_embedding_drift",
    "encode_texts_mean_pool",
    "monitor_new_batch",
    "CLASSES",
    "VALID_LABELS",
    "RANDOM_SEED",
    "TORCH_DEVICE",
    "EN_SENT_MODEL",
    "MULTI_SENT_MODEL",
    "EMOTION_MODEL",
    "EMB_ENCODER_NAME",
]
