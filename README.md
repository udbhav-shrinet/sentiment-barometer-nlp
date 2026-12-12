# 🛰️ Sentiment Barometer NLP: Multi-Lingual Enrichment, Statistical Triangulation & MLOps Drift Monitoring

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Transformers-orange)](https://huggingface.co/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A production-ready NLP enrichment, statistical triangulation, and continuous MLOps drift-monitoring pipeline engineered to process large multi-sheet media datasets (e.g., `sentiment-barometer-integrated.xlsx`).

This repository transitions a single-model baseline script into an institutional-grade, multi-lingual analytical framework capable of local Hugging Face GPU batch inference with **zero API rate limits** (scaling to 100,000+ articles in ~2–5 minutes on a standard Google Colab T4 GPU).

---

## 📑 Table of Contents
1. [Repository Layout](#-repository-layout)
2. [Architectural Overview](#-architectural-overview)
3. [Model Registry & Licensing Guidelines](#-model-registry--licensing-guidelines)
4. [Part 1: Multi-Lingual NLP Enrichment & Deduplication](#-part-1-multi-lingual-nlp-enrichment--deduplication)
5. [Part 2: Statistical & Cross-Channel Triangulation](#-part-2-statistical--cross-channel-triangulation)
6. [Part 3: Evaluation, Fine-Tuning & MLOps Drift Monitoring](#-part-3-evaluation-fine-tuning--mlops-drift-monitoring)
7. [Installation & Reproduction Guide](#-installation--reproduction-guide)
8. [Self-Check & Unit Tests](#-self-check--unit-tests)
9. [Documentation & Changelog](#-documentation--changelog)

---

## 📂 Repository Layout

```
sentiment-barometer-nlp/
├── notebooks/
│   ├── All_News_Sentiment_Classification_v1.ipynb  # Initial single-model baseline script
│   └── All_News_Sentiment_Classification_v3.ipynb  # 30-cell end-to-end production pipeline (Colab T4)
├── src/
│   ├── __init__.py                                 # Package export interface
│   ├── config.py                                   # Hyperparameters, model IDs, schemas, and thresholds
│   ├── enrichment.py                               # Script routing, probabilities, emotion, TF-IDF dedup
│   ├── analytics.py                                # Grouped bootstrap CIs, temporal surges, triangulation
│   ├── evaluation.py                               # Blind gold template, OvR ROC/AUC, ref batch selection
│   ├── finetune.py                                 # GroupShuffleSplit fine-tuning + McNemar promotion gate
│   └── drift_monitor.py                            # PSI, KS-Holm, Domain-AUC, MMD^2 drift monitoring
├── docs/
│   ├── Sentiment_Pipeline_v3_Changelog.md          # Technical changelog markdown specification
│   └── Sentiment_Pipeline_v3_Changelog.pdf         # Publication-ready executive PDF report
├── tests/
│   └── test_pipeline.py                            # Unit tests for mathematics, metrics, and routing
├── checkpoints_v2/                                 # Gitignored runtime artifacts (model cards, parquets, plots)
│   └── .gitkeep
├── requirements.txt                                # Production Python dependencies
├── .gitignore                                      # Safe exclusion of datasets, weights, and caches
└── README.md                                       # Comprehensive system documentation
```

---

## 🏗️ Architectural Overview

```
                                 ┌──────────────────────────────────────────────┐
                                 │   sentiment-barometer-integrated.xlsx        │
                                 │   (📰 All News, Surveys, Social Media)       │
                                 └──────────────────────┬───────────────────────┘
                                                        │
                    ┌───────────────────────────────────┴───────────────────────────────────┐
                    ▼                                                                       ▼
    ┌───────────────────────────────┐                                       ┌───────────────────────────────┐
    │  Unicode Script: Latin        │                                       │  Unicode Script: Non-Latin    │
    │  finiteautomata/bertweet-base │                                       │  cardiffnlp/twitter-xlm-r-base│
    └───────────────┬───────────────┘                                       └───────────────┬───────────────┘
                    └───────────────────────────────────┬───────────────────────────────────┘
                                                        │
                                                        ▼
                        ┌───────────────────────────────────────────────────────────────┐
                        │   Probability Vectors: [P(POS), P(NEU), P(NEG)]               │
                        │   Continuous Polarity: P(POS) - P(NEG)                        │
                        │   Normalized Shannon Entropy: H_norm in [0, 1]                │
                        │   Confidence Margin: p(1) - p(2) (Ambiguity < 0.15)           │
                        │   Emotion: j-hartmann/emotion-english-distilroberta-base      │
                        │   TF-IDF Cosine Syndication Clustering (sim >= 0.82)          │
                        │   Domain Theme Flags (Safety, Outage, Solar, Tariff, Infra)   │
                        └───────────────────────────────┬───────────────────────────────┘
                                                        │
                    ┌───────────────────────────────────┴───────────────────────────────────┐
                    ▼                                                                       ▼
    ┌───────────────────────────────┐                                       ┌───────────────────────────────┐
    │  Statistical Triangulation    │                                       │  MLOps Quality & Drift Suite  │
    │  - 95% Bootstrap CIs          │                                       │  - Blind Gold Label Sampling  │
    │  - Confidence-Weighted Pol    │                                       │  - Multi-Class OvR ROC / AUC  │
    │  - Unique-Only Polarity       │                                       │  - Lower-Bound Ref Selection  │
    │  - Rolling Volatility & Surges│                                       │  - GroupShuffleSplit Trainer  │
    │  - Social & Survey Tests      │                                       │  - McNemar Exact Promotion    │
    └───────────────────────────────┘                                       │  - Multi-Layer Drift (PSI/KS) │
                                                                            └───────────────────────────────┘
```

---

## 🤖 Model Registry & Licensing Guidelines

| Pipeline Role | Model Hugging Face Identifier | License | Architectural Rationale |
| :--- | :--- | :--- | :--- |
| **English Sentiment** | `finiteautomata/bertweet-base-sentiment-analysis` | Non-Commercial / Research | Trained specifically on short-form social and news headlines; superior zero-shot performance on headline syntax. |
| **English Commercial Alternative** | `cardiffnlp/twitter-roberta-base-sentiment-latest` | Apache-2.0 | Drop-in commercial replacement for BERTweet with permissive enterprise licensing. |
| **Multilingual Sentiment** | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | MIT | Cross-lingual XLM-RoBERTa architecture supporting Devanagari (Hindi) and Odia scripts. |
| **Affective Nuance** | `j-hartmann/emotion-english-distilroberta-base` | Apache-2.0 | 7-class discrete emotion detection (`anger`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `surprise`). |
| **Embedding Drift** | `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | Ultra-fast 384-dimensional dense sentence embeddings for semantic distribution tracking. |

> **Enterprise License Note:** If deploying this pipeline for commercial purposes without an academic research exemption, update `EN_SENT_MODEL` in `src/config.py` to `cardiffnlp/twitter-roberta-base-sentiment-latest`.

---

## 🔬 Part 1: Multi-Lingual NLP Enrichment & Deduplication

### 1. Headline Cleaning & Script Routing
- **Google News RSS Artifact Removal:** Strips trailing `" - Publisher"` strings using regex boundary checks to prevent publisher names from introducing sentiment bias.
- **Unicode Script Routing:** Evaluates character codepoint distributions:
  - Devanagari (`[\u0900-\u097F]`) & Odia (`[\u0B00-\u0B7F]`) $\rightarrow$ Routed to `twitter-xlm-roberta-base-sentiment`
  - Latin (`[A-Za-z]`) $\rightarrow$ Routed to `bertweet-base-sentiment-analysis`

### 2. Probability Vector & Epistemic Uncertainty Metrics
Rather than retaining only a discrete class label, the pipeline records the full probability simplex:
- **Net Sentiment Polarity:**
  $$\text{Net\_Sentiment\_Polarity} = P(\text{POS}) - P(\text{NEG}) \in [-1.0, +1.0]$$
- **Normalized Shannon Entropy:**
  $$H_{\text{norm}} = -\frac{\sum_{c \in \{\text{POS}, \text{NEU}, \text{NEG}\}} p_c \ln(p_c)}{\ln(3)} \in [0.0, 1.0]$$
- **Confidence Margin & Ambiguity:**
  $$\text{Confidence\_Margin} = p_{(1)} - p_{(2)}$$
  $$\text{Is\_Ambiguous} = \text{Confidence\_Margin} < 0.15$$

### 3. Lexical Complexity & Domain Themes
- **Lexical Diversity:** Computes Type-Token Ratio (TTR), uppercase intensity (`Caps_Ratio`), and punctuation density (`Punct_Intensity`).
- **Domain Indicators:** Regex extraction flags presence of financial metrics (`$`, `₹`, `MW`, `crore`, `lakh`) and 5 sector themes:
  - `Theme_Safety_Shock` (electrocution, shock, live wire, fatalities)
  - `Theme_Outage_Grid` (blackout, load shedding, grid failure)
  - `Theme_Solar_Renewables` (solar, rooftop, clean energy, PM Surya)
  - `Theme_Billing_Tariff` (tariff, smart meter, subsidy, discom)
  - `Theme_Infra_Invest` (investment, MoU, modernization, Tata Power)

### 4. TF-IDF Cosine Syndication Clustering
News aggregators often republish identical wire articles across dozens of regional portals, artificially inflating negative or positive sentiment volume.
- Extracts character and word n-grams (1, 2) across headlines (`max_features=25,000`).
- Computes pairwise cosine similarity matrix.
- Clusters articles exceeding $\text{cosine similarity} \ge 0.82$ into `Story_Cluster_ID`.
- Assigns `Syndication_Count` and flags `Is_Unique_Story = True` for the first chronological appearance.

---

## 📊 Part 2: Statistical & Cross-Channel Triangulation

### 1. Robust Parametric & Non-Parametric Aggregation
For every dimension (`Category`, `Query`, `Source`), the pipeline computes:
- Sample Mean, Median, Standard Deviation ($ddof=1$), and Interquartile Range (IQR).
- **95% Bootstrap Confidence Intervals:** 500-repetition resampled empirical intervals guarding against skewness.
- **Confidence-Weighted Polarity:**
  $$\text{Conf\_Weighted\_Polarity} = \frac{\sum_i \text{Polarity}_i \cdot \text{Sentiment\_Score}_i}{\sum_i \text{Sentiment\_Score}_i}$$
- **Unique-Story-Only Polarity:** Computes mean polarity restricted strictly to `Is_Unique_Story == True` to eliminate wire-syndication distortion.

### 2. Temporal Anomaly & Negative Surge Detection
- Groups articles by day and generates 7-day and 30-day rolling polarity averages.
- Calculates 30-day rolling sentiment volatility ($\sigma_{30D}$).
- **Daily Negative Surge Z-Score:**
  $$Z_{\text{neg}} = \frac{\text{Daily\_Neg\_Count} - \mu_{\text{neg}}}{\sigma_{\text{neg}}}$$
  Flags days with $Z_{\text{neg}} > 2.0$ as critical public relations or operational outage events.

### 3. Cross-Channel Triangulation
- **Social Media:** Scores pre-campaign and post-campaign YouTube/Instagram posts, weighting sentiment by $\ln(\text{Views} + 1)$ and $\ln(\text{Likes} + 1)$.
- **Field Surveys:** Conducts two-sample **Mann-Whitney U tests** (on ordinal mapped sentiment) and **Chi-Square ($\chi^2$) contingency tests** across pre-campaign ($N=100$) and post-campaign ($N=40$) field survey datasets to test statistical significance ($p < 0.05$).

---

## 🛡️ Part 3: Evaluation, Fine-Tuning & MLOps Drift Monitoring

### 1. Non-Circular Gold Label Workflow
Treating an unverified base model as ground truth creates self-fulfilling validation loops. The pipeline introduces a strict human-in-the-loop gate:
1. When `GOLD_LABELS_PATH = None`, it generates `gold_labelling_template.xlsx` containing $N=800$ unique stories.
2. **Uncertainty Oversampling:** 30% of the sample is explicitly drawn from the bottom quartile of `Confidence_Margin`.
3. **Stratification:** The remaining 70% is stratified across $\text{Script} \times \text{Category} \times \text{Sentiment\_Class}$.
4. **Blind Annotations:** Model predictions are excluded to prevent annotator anchoring bias.
5. **Validation:** Injects openpyxl dropdown constraints (`POS`, `NEU`, `NEG`).

### 2. Batch Construction & Multi-Class ROC/AUC
- Partitions articles into batches (`time`-ordered or `random`) with `BATCH_SIZE_ROWS = 2000`.
- Requires a minimum sample support of `MIN_GOLD_PER_BATCH = 30`.
- Evaluates per-batch:
  - Accuracy, Balanced Accuracy, and Macro-F1.
  - One-vs-Rest (OvR) ROC curves for each class (`POS`, `NEU`, `NEG`).
  - Decision-threshold (argmax) True Positive Rate (TPR) and False Positive Rate (FPR).
  - 1,000-repetition bootstrap 95% confidence intervals for Macro-AUC.

### 3. Reference Batch Selection
> **Guarding Against the Winner's Curse:** Selecting the batch with the highest point-estimate accuracy systematically selects for sample noise or easy headlines. The pipeline ranks batches by the **lower bound of the 95% bootstrap confidence interval of Macro-AUC** (`auc_ci_low`), using the winning batch strictly as a baseline for drift detection.

### 4. Cluster-Grouped Fine-Tuning & McNemar Promotion Gate
- **Zero Data Leakage:** Splits gold data using `GroupShuffleSplit` on `Story_Cluster_ID` (70% train / 15% validation / 15% held-out test). Syndicated duplicates never cross splits.
- **Class Imbalance Handling:** Injects inverse-frequency loss weights into `Trainer.compute_loss`.
- **Promotion Gate:** Candidate models are promoted if and only if held-out test Macro-F1 improves AND passes an **exact McNemar binomial test** ($p < 0.05$). Writes `model_card.json`.
- **Active Learning:** Automatically exports `checkpoints_v2/active_learning_next_200.xlsx` targeting the most ambiguous unlabelled headlines.

### 5. Multi-Layer Production Drift Monitoring (`monitor_new_batch`)
Incoming batches are monitored across four telemetry layers:
1. **Continuous Univariate Drift:** Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS) tests with **Holm-Bonferroni correction** ($\alpha = 0.01$) across `Net_Sentiment_Polarity`, `Entropy_Norm`, `Confidence_Margin`, and `Title_Words`.
2. **Categorical Composition Drift:** PSI and $\chi^2$ tests on `Sentiment_Class`, `Script`, `Category`, and top `Source` distributions.
3. **Multivariate Semantic Drift:** Generates sentence embeddings with `all-MiniLM-L6-v2` and tests distribution divergence via:
   - 3-fold cross-validated **Domain-Classifier ROC-AUC** ($0.50 = \text{identical}$, $\ge 0.70 = \text{ALERT}$).
   - Linear-kernel Maximum Mean Discrepancy ($\text{MMD}^2$).
4. **Performance Drift:** Flags an alert if human gold Macro-AUC drops by $\ge 0.05$ against the reference baseline.

---

## 🚀 Installation & Reproduction Guide

### Local Installation
```bash
# Clone the repository
git clone https://github.com/udbhav-shrinet/sentiment-barometer-nlp.git
cd sentiment-barometer-nlp

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Google Colab Execution (Zero Rate-Limit GPU Inference)
1. Open Google Colab and set hardware accelerator to **T4 GPU** (`Runtime > Change runtime type > T4 GPU`).
2. Upload `notebooks/All_News_Sentiment_Classification_v3.ipynb`.
3. Upload `sentiment-barometer-integrated.xlsx` when prompted in Cell 5.
4. Run all cells. The pipeline automatically scores all 18,606 rows in ~2–5 minutes, exports the enriched workbook (`sentiment-barometer-classified-v2.xlsx`), and produces all evaluation figures.

---

## 🧪 Self-Check & Unit Tests

The mathematical formulas, script routing, probability derivations, and statistical tests are covered by an automated test suite:

```bash
# Run sanity tests
python3 -m pytest tests/test_pipeline.py -v
```

Verified test coverage includes:
- `clean_news_title`: Suffix stripping and length boundaries.
- `detect_script`: Script detection across Latin, Devanagari, and Odia unicode blocks.
- `extract_prob_dict`: Simplex normalization and label canonicalization.
- `compute_derived_probability_metrics`: Polarity bounds $[-1, +1]$, Shannon entropy $[0, 1]$, and ambiguity boundaries.
- `compute_lexical_features`: Theme identification, financial unit detection, and uppercase ratio.
- `cluster_syndication`: TF-IDF cosine similarity cluster integrity.
- `bootstrap_ci`: Non-parametric empirical confidence interval coverage.
- `compute_psi`: Stability and shift divergence verification.
- `mcnemar_exact_pvalue`: Binomial discordant pair significance verification.

---

## 📄 Documentation & Changelog

- **Executive PDF Report:** [`docs/Sentiment_Pipeline_v3_Changelog.pdf`](docs/Sentiment_Pipeline_v3_Changelog.pdf)
- **Technical Specification:** [`docs/Sentiment_Pipeline_v3_Changelog.md`](docs/Sentiment_Pipeline_v3_Changelog.md)

---

## 👥 Attribution & Authorship

Developed and engineered by **Udbhav Shrinet** ([@udbhav-shrinet](https://github.com/udbhav-shrinet)).  
Co-authored with UDI Terminal Copilot.
