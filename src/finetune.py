"""
Part 3: Cluster-Grouped Fine-Tuning & McNemar Exact Promotion Gate.
"""

import os
import json
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        Trainer,
        TrainingArguments,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
    )
    from datasets import Dataset
    HF_TRAINER_AVAILABLE = True
except ImportError:
    torch = None
    HF_TRAINER_AVAILABLE = False

from src.config import (
    RANDOM_SEED,
    TORCH_DEVICE,
    CKPT_DIR,
    FT_EPOCHS,
    FT_TRAIN_BATCH_SIZE,
    FT_EVAL_BATCH_SIZE,
    FT_LEARNING_RATE,
    FT_WEIGHT_DECAY,
)


def mcnemar_exact_pvalue(y_true: np.ndarray, pred_base: np.ndarray, pred_ft: np.ndarray) -> tuple:
    """
    Computes exact two-sided McNemar binomial test comparing baseline vs fine-tuned models.
    b: Baseline correct, fine-tuned incorrect
    c: Baseline incorrect, fine-tuned correct
    """
    b = int(((pred_base == y_true) & (pred_ft != y_true)).sum())
    c = int(((pred_base != y_true) & (pred_ft == y_true)).sum())
    n_discordant = b + c
    if n_discordant == 0:
        return 1.0, b, c
    pval = float(stats.binomtest(min(b, c), n=n_discordant, p=0.5, alternative="two-sided").pvalue)
    return pval, b, c


def finetune_language_model(
    lang_df: pd.DataFrame,
    base_model_name: str,
    lang_tag: str,
    save_dir: str,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Fine-tunes transformer model on human gold labels:
    - Splits by Story_Cluster_ID (70/15/15 train/val/test) to prevent wire duplicate leakage
    - Applies inverse-frequency class weights for class balance
    - Evaluates against baseline on held-out test set
    - Promotes only if test macro_f1 improves and McNemar p < 0.05
    """
    if len(lang_df) < 40 or lang_df["human_label"].nunique() < 2:
        return None

    label2id = {"NEG": 0, "NEU": 1, "POS": 2}
    id2label = {0: "NEG", 1: "NEU", 2: "POS"}
    work = lang_df.copy()
    work["label"] = work["human_label"].map(label2id)

    # Cluster-grouped train/val/test split (70/15/15)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(work, work["label"], groups=work["Story_Cluster_ID"]))
    train_df = work.iloc[train_idx].reset_index(drop=True)
    temp_df = work.iloc[temp_idx].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["label"], groups=temp_df["Story_Cluster_ID"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    def tok_fn(batch):
        return tokenizer(batch["Clean_Headline"], truncation=True, max_length=128)

    ds_train = Dataset.from_pandas(train_df[["Clean_Headline", "label"]]).map(tok_fn, batched=True)
    ds_val = Dataset.from_pandas(val_df[["Clean_Headline", "label"]]).map(tok_fn, batched=True)
    ds_test = Dataset.from_pandas(test_df[["Clean_Headline", "label"]]).map(tok_fn, batched=True)

    # Class weighting for CrossEntropyLoss
    counts = np.bincount(train_df["label"].values, minlength=3).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    class_weights = torch.tensor((counts.sum() / (3.0 * counts)), dtype=torch.float32).to(TORCH_DEVICE)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
            loss = loss_fct(logits.view(-1, 3), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    def compute_metrics_fn(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        }

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=3,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    out_ckpt = os.path.join(CKPT_DIR, f"ft_{lang_tag}_runs")
    args = TrainingArguments(
        output_dir=out_ckpt,
        num_train_epochs=FT_EPOCHS,
        per_device_train_batch_size=FT_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=FT_EVAL_BATCH_SIZE,
        learning_rate=FT_LEARNING_RATE,
        weight_decay=FT_WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        seed=seed,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    trainer.train()

    # Held-out test evaluation
    test_logits = trainer.predict(ds_test).predictions
    test_probs = torch.softmax(torch.tensor(test_logits), dim=-1).numpy()
    ft_pred_ids = np.argmax(test_probs, axis=1)
    ft_preds = np.array([id2label[i] for i in ft_pred_ids])

    y_test_true = test_df["human_label"].values
    base_preds = test_df.get("Sentiment_Class", np.array(["NEU"] * len(test_df))).values

    base_f1 = f1_score(y_test_true, base_preds, average="macro", zero_division=0)
    ft_f1 = f1_score(y_test_true, ft_preds, average="macro", zero_division=0)
    pval, b_cnt, c_cnt = mcnemar_exact_pvalue(y_test_true, base_preds, ft_preds)

    promoted = bool((ft_f1 > base_f1) and (pval < 0.05))

    if promoted:
        os.makedirs(save_dir, exist_ok=True)
        trainer.save_model(save_dir)
        tokenizer.save_pretrained(save_dir)

    return {
        "language": lang_tag,
        "train_n": len(train_df),
        "val_n": len(val_df),
        "test_n": len(test_df),
        "baseline_macro_f1": round(float(base_f1), 4),
        "finetuned_macro_f1": round(float(ft_f1), 4),
        "mcnemar_pvalue": round(float(pval), 6),
        "promoted": promoted,
    }


def export_active_learning_sample(
    df: pd.DataFrame,
    labelled_ids: set,
    output_path: str = "checkpoints_v2/active_learning_next_200.xlsx",
    top_n: int = 200,
) -> pd.DataFrame:
    """Exports top unlabelled unique stories with smallest confidence margins for active learning."""
    pool = df[(df.get("Is_Unique_Story", True) == True) & (~df["row_id"].isin(labelled_ids))].copy()
    al_sample = pool.sort_values("Confidence_Margin", ascending=True).head(top_n)
    al_out = pd.DataFrame({
        "row_id": al_sample["row_id"].astype(int),
        "Clean_Headline": al_sample["Clean_Headline"],
        "Script": al_sample["Script"],
        "Source": al_sample.get("Source", "").fillna(""),
        "human_label": "",
        "notes": "",
    })
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    al_out.to_excel(output_path, index=False)
    return al_out
