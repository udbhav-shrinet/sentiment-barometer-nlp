# Sentiment Barometer Pipeline v3: Architectural Evolution & Technical Changelog

## Executive Summary
This document outlines the architectural transition from the single-model baseline script (`All_News_Sentiment_Classification_v1.ipynb`) to the enterprise-grade, multi-lingual NLP enrichment, statistical triangulation, and MLOps drift-monitoring pipeline (`All_News_Sentiment_Classification_v3.ipynb`).

---

## 1. Version Comparison Matrix

| Capability / Metric | v1 Baseline (`Final_sentiment_classification(hf).ipynb`) | v3 Production Pipeline (`All_News_Sentiment_Classification_v3.ipynb`) |
| :--- | :--- | :--- |
| **Model Architecture** | Single English baseline (`distilbert` or single pipeline) | Dual specialized architectures: `finiteautomata/bertweet-base` (Latin) + `cardiffnlp/twitter-xlm-roberta-base` (Devanagari/Odia) |
| **Output Granularity** | Discrete label + single scalar confidence | Full 3-class probability vector: $[P(\text{POS}), P(\text{NEU}), P(\text{NEG})]$ normalized to 1.0 |
| **Polarity Modeling** | Categorical (`POSITIVE`/`NEGATIVE`) | Continuous Net Polarity: $P(\text{POS}) - P(\text{NEG}) \in [-1.0, +1.0]$ |
| **Epistemic Uncertainty**| None | Normalized Shannon Entropy $H \in [0.0, 1.0]$ and Confidence Margin $p_{(1)} - p_{(2)}$ |
| **Ambiguity Flagging** | None | Boolean flag `Is_Ambiguous = True` when $p_{(1)} - p_{(2)} < 0.15$ |
| **Affective Nuance** | Sentiment only | 7-class emotion modeling via `j-hartmann/emotion-english-distilroberta-base` |
| **Syndication Handling** | Raw rows treated as independent | TF-IDF (1,2-gram) + Cosine Similarity ($\ge 0.82$) clustering into `Story_Cluster_ID` |
| **Domain Feature Engine**| None | Title length, words, Lexical TTR, caps ratio, punctuation intensity, financial tokens, 5 domain themes |
| **Statistical Rigor** | Sample means only | 95% non-parametric bootstrap CIs, IQR, Confidence-Weighted Polarity, Unique-Story Polarity |
| **Temporal Dynamics** | Static counts | 7-day & 30-day rolling polarity, 30-day volatility, Daily Negative Surge $Z$-score ($Z > 2.0$) |
| **Cross-Channel Triangulation** | None | Social media view/like-weighted sentiment; Survey Pre vs Post Mann-Whitney U & $\chi^2$ significance |
| **Gold Ground Truth** | None / circular reliance on model predictions | Blind stratified template ($N=800$, 30% margin oversample), Excel validation, zero annotator anchoring |
| **Evaluation Metrics** | Accuracy only | Multi-class One-vs-Rest ROC curves, argmax TPR/FPR, balanced accuracy, macro-F1, macro/weighted AUC |
| **Reference Selection** | Heuristic / winner's curse risk | Ranked by lower bound of 95% bootstrap CI of macro-AUC (`auc_ci_low`) |
| **Fine-Tuning Hygiene** | Random split (high data leakage) | `GroupShuffleSplit` on `Story_Cluster_ID` (70/15/15) to eliminate wire duplicate leakage |
| **Model Promotion Gate** | Unverified point estimate | Exact McNemar binomial test ($p < 0.05$) + held-out test macro-F1 improvement |
| **MLOps Drift Detection**| None | Continuous PSI + KS-test (Holm-Bonferroni), Categorical PSI + $\chi^2$, Domain-Classifier AUC, $\text{MMD}^2$ |

---

## 2. Mathematical Formulations

### Continuous Net Sentiment Polarity
$$ \text{Net\_Sentiment\_Polarity} = P(\text{POS}) - P(\text{NEG}) \in [-1.0, +1.0] $$
Provides a zero-centered continuous metric where $+1.0$ represents absolute positive consensus, $0.0$ neutral or balanced reporting, and $-1.0$ severe negative coverage.

### Normalized Shannon Entropy
$$ H_{\text{norm}} = -\frac{\sum_{c \in \{\text{POS}, \text{NEU}, \text{NEG}\}} p_c \ln(p_c)}{\ln(3)} \in [0.0, 1.0] $$
Measures the epistemic dispersion across the 3 classes. A value near $0.0$ denotes absolute model certainty, while $1.0$ indicates maximum uncertainty (uniform distribution $p = [1/3, 1/3, 1/3]$).

### Decision Margin & Borderline Flag
$$ \text{Confidence\_Margin} = p_{(1)} - p_{(2)} $$
$$ \text{Is\_Ambiguous} = \mathbf{1}_{(\text{Confidence\_Margin} < 0.15)} $$
Identifies headlines on the decision boundary between classes, directing human annotation effort where the model is least decisive.

### Population Stability Index (PSI)
$$ \text{PSI} = \sum_{b=1}^{B} (P_{\text{new}, b} - P_{\text{ref}, b}) \times \ln\left(\frac{P_{\text{new}, b}}{P_{\text{ref}, b}}\right) $$
- $\text{PSI} < 0.10$: Stable distribution (OK)
- $0.10 \le \text{PSI} < 0.25$: Moderate distribution shift (WARN)
- $\text{PSI} \ge 0.25$: Significant population drift (ALERT)

### Domain-Classifier Multivariate Semantic Drift
Constructs a balanced dataset separating reference batch embeddings ($y=0$) from arriving batch embeddings ($y=1$) and fits an $\ell_2$-regularized logistic regression classifier with 3-fold stratified cross-validation:
$$ \text{Domain\_AUC} \approx 0.50 \implies \text{No Semantic Shift} $$
$$ \text{Domain\_AUC} \ge 0.70 \implies \text{Severe Semantic / Vocabulary Drift} $$

---

## 3. Human-in-the-Loop MLOps Lifecycle

1. **Cold-Start Generation:** With `GOLD_LABELS_PATH = None`, the pipeline extracts $N=800$ unique stories stratified by script, category, and sentiment, oversampling the most ambiguous 30%.
2. **Blind Annotation:** Annotators select from validated dropdowns (`POS`, `NEU`, `NEG`) without seeing model output.
3. **Cluster-Grouped Split:** Data is partitioned by `Story_Cluster_ID` ensuring no duplicated wire articles cross train/val/test splits.
4. **Promotion Decision:** Model is fine-tuned with inverse class weights; candidate is promoted if and only if:
   $$\text{Macro-F1}_{\text{FT}} > \text{Macro-F1}_{\text{Base}} \quad \text{and} \quad p_{\text{McNemar}} < 0.05$$
5. **Continuous Telemetry:** Incoming batches are scanned for univariate continuous drift, categorical composition drift, semantic embedding drift, and macro-AUC performance drops.
