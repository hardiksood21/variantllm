import os
import sys

# Ensure offline loading for cached model weights
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix
)

# Add src and project root to python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(project_root, "src"))
sys.path.insert(0, project_root)

from variantllm.inference.scorer import ZeroShotVariantScorer
from data.curate_clinvar_benchmark import save_clinvar_benchmark

def bootstrap_metric_ci(y_true, y_scores, metric_fn, n_bootstraps=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(metric_fn(y_true[idx], y_scores[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def evaluate_clinvar_benchmark(data_path=None):
    if data_path is None:
        data_path = os.path.join(project_root, "data", "processed", "clinvar_benchmark_sample.csv")
    print("=" * 72)
    print("VariantLLM: Zero-Shot Foundation Model ClinVar Benchmark Evaluation")
    print("=" * 72)

    df = save_clinvar_benchmark(data_path)
    print(f"Loaded {len(df)} verified ClinVar variants across: {df['gene'].unique().tolist()}")

    scorer = ZeroShotVariantScorer(model_name="facebook/esm2_t6_8M_UR50D")

    y_true = []
    y_scores = []
    y_pred = []
    results = []

    print("\nExecuting Masked-Marginal Zero-Shot Scoring across all variants...")
    for _, row in df.iterrows():
        res = scorer.score_sequence_pair(row["wt_seq"], row["mut_seq"])

        true_label = int(row["label"])
        pred_label = 1 if res["zero_shot_llr_score"] >= 1.5 else 0
        if true_label == 1 and pred_label == 1:
            outcome = "TP"
        elif true_label == 0 and pred_label == 1:
            outcome = "FP"
        elif true_label == 1 and pred_label == 0:
            outcome = "FN"
        else:
            outcome = "TN"

        y_true.append(true_label)
        y_scores.append(res["zero_shot_llr_score"])
        y_pred.append(pred_label)

        results.append({
            "Gene": row["gene"],
            "Protein Change": row["protein_change"],
            "ClinVar Accession": row.get("clinvar_accession", ""),
            "Review Status": row.get("review_status", ""),
            "ClinVar Label": row["clinical_significance"],
            "True Label": true_label,
            "Predicted Class": "Pathogenic" if pred_label == 1 else "Benign",
            "Outcome": outcome,
            "Pathogenicity Prob": round(res["pathogenicity_prob"], 4),
            "Zero-Shot LLR (Score)": round(res["zero_shot_llr_score"], 4),
            "Site Entropy": round(res["site_entropy"], 4)
        })
        print(
            f"  [{row['gene']} {row['protein_change']} | {row.get('clinvar_accession','')}] "
            f"True: {row['clinical_significance']} | LLR: {res['zero_shot_llr_score']:+.3f} | {outcome}"
        )

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    y_pred = np.array(y_pred)

    roc_auc = roc_auc_score(y_true, y_scores)
    pr_auc = average_precision_score(y_true, y_scores)
    roc_ci = bootstrap_metric_ci(y_true, y_scores, roc_auc_score)
    pr_ci = bootstrap_metric_ci(y_true, y_scores, average_precision_score)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    mcc = matthews_corrcoef(y_true, y_pred)

    print("\n" + "=" * 72)
    print("CLINVAR ZERO-SHOT MASKED-MARGINAL BENCHMARK SUMMARY")
    print("=" * 72)
    print(f"  * Total Variants:               {len(y_true)} ({int(y_true.sum())} Pathogenic, {int((1 - y_true).sum())} Benign)")
    print(f"  * ROC-AUC Score:                {roc_auc:.4f} (95% CI: [{roc_ci[0]:.4f}, {roc_ci[1]:.4f}])")
    print(f"  * PR-AUC (Avg Precision) Score: {pr_auc:.4f} (95% CI: [{pr_ci[0]:.4f}, {pr_ci[1]:.4f}])")
    print(f"  * Accuracy (at LLR >= 1.5):     {acc:.2%}")
    print(f"  * Sensitivity / Recall:         {rec:.2%} ({tp}/{tp + fn})")
    print(f"  * Specificity:                  {spec:.2%} ({tn}/{tn + fp})")
    print(f"  * Precision (Pathogenic):       {prec:.2%}")
    print(f"  * F1-Score:                     {f1:.4f}")
    print(f"  * Matthews Correlation (MCC):   {mcc:.4f}")
    print(f"  * Confusion Matrix (TN={tn}, FP={fp}, FN={fn}, TP={tp}):\n{cm}")
    print("=" * 72)

    res_df = pd.DataFrame(results)
    out_csv = os.path.join(project_root, "data", "processed", "clinvar_evaluation_results.csv")
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved detailed evaluation metrics to {out_csv}")
    return {
        "roc_auc": roc_auc,
        "roc_ci": roc_ci,
        "pr_auc": pr_auc,
        "pr_ci": pr_ci,
        "accuracy": acc,
        "recall": rec,
        "specificity": spec,
        "precision": prec,
        "f1_score": f1,
        "mcc": mcc,
        "results_df": res_df
    }

if __name__ == "__main__":
    evaluate_clinvar_benchmark()
