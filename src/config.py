"""
Global Configuration & Thresholds for Sentiment Barometer NLP Pipeline.
"""

import os
# Random Seed for Reproducibility
RANDOM_SEED = 42

# Device Configuration
try:
    import torch
    TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DEVICE_ID = 0 if torch.cuda.is_available() else -1
except ImportError:
    torch = None
    TORCH_DEVICE = "cpu"
    DEVICE_ID = -1

# Directory Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints_v2")
os.makedirs(CKPT_DIR, exist_ok=True)

# Model Registry
# NOTE: finiteautomata/bertweet-base-sentiment-analysis is licensed for non-commercial/research.
# If deploying commercially, switch to cardiffnlp/twitter-roberta-base-sentiment-latest (Apache-2.0).
EN_SENT_MODEL = "finiteautomata/bertweet-base-sentiment-analysis"
MULTI_SENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
EMB_ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Inference Parameters
INFERENCE_BATCH_SIZE = 128
MAX_TOKEN_LENGTH = 128
CHECKPOINT_EVERY = 10000

# Deduplication Parameters
TFIDF_SIM_THRESHOLD = 0.82
TFIDF_MAX_FEATURES = 25000
TFIDF_CHUNK_SIZE = 1000

# Canonical Classes and Normalized Mapping
CLASSES = ["POS", "NEU", "NEG"]
LABEL_NORMALIZER = {
    "POS": "POS", "POSITIVE": "POS", "LABEL_2": "POS",
    "NEU": "NEU", "NEUTRAL": "NEU", "LABEL_1": "NEU",
    "NEG": "NEG", "NEGATIVE": "NEG", "LABEL_0": "NEG",
}
VALID_LABELS = {"POS", "NEU", "NEG"}

# Part 3 Batch & Evaluation Configuration
BATCH_MODE = "rows"        # "rows" or "count"
BATCH_SIZE_ROWS = 2000
N_BATCHES = 10
BATCH_BY = "time"          # "time" or "random"

GOLD_SAMPLE_SIZE = 800     # Sampling budget for gold template
MIN_GOLD_PER_BATCH = 30    # Minimum gold rows for reliable ROC/AUC
BOOTSTRAP_REPS = 1000      # Repetitions for 95% bootstrap CIs
ACTIVE_LEARNING_SIZE = 200 # Rows for next active learning round

# Statistical & Drift Monitoring Thresholds
PSI_WARN = 0.10            # Moderate distribution shift
PSI_ALERT = 0.25           # Significant distribution shift (alert)
KS_ALPHA = 0.01            # Alpha for KS-test (with Holm-Bonferroni correction)
AUC_DROP_ALERT = 0.05      # Alert threshold for drop in gold macro-AUC vs reference
EMB_DOMAIN_AUC_WARN = 0.62 # Warning threshold for domain-classifier AUC
EMB_DOMAIN_AUC_ALERT = 0.70# Alert threshold for domain-classifier AUC

# Ambiguity Threshold
AMBIGUITY_MARGIN_THRESHOLD = 0.15

# Fine-Tuning Hyperparameters
FT_EPOCHS = 3
FT_TRAIN_BATCH_SIZE = 32
FT_EVAL_BATCH_SIZE = 64
FT_LEARNING_RATE = 2e-5
FT_WEIGHT_DECAY = 0.01
