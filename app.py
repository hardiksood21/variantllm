import os
import sys

# Add repo root and src to python path for seamless execution on Hugging Face Spaces
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, REPO_ROOT)

import gradio as gr
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

try:
    import spaces
    has_spaces = True
except ImportError:
    has_spaces = False

from variantllm.inference.scorer import ZeroShotVariantScorer
from data.curate_clinvar_benchmark import CLINICAL_VARIANTS

# Load Foundation Model
scorer = ZeroShotVariantScorer(model_name="facebook/esm2_t6_8M_UR50D")

PRESETS = {}
for item in CLINICAL_VARIANTS:
    short_sig = "Pathogenic" if item["label"] == 1 else "Benign"
    label_key = f"{item['gene']} {item['protein_change']} ({item['clinvar_accession']} - {short_sig})"
    PRESETS[label_key] = (
        item["gene"],
        item["protein_change"],
        item["wt_seq"],
        item["mut_seq"],
        item["clinvar_accession"],
        item["clinical_significance"],
    )

DEFAULT_PRESET = next(iter(PRESETS.keys()))

def _predict_single(gene, anno, wt_seq, mut_seq):
    if not wt_seq or not mut_seq or len(wt_seq) < 3 or len(mut_seq) < 3:
        return "<p style='color:red;'>Error: Please provide valid protein sequences of at least 3 residues.</p>", 0.0, 0.0, 0.0, pd.DataFrame()
        
    res = scorer.score_sequence_pair(wt_seq, mut_seq)
    
    summary_df = pd.DataFrame([{
        "Gene Symbol": gene,
        "HGVS Annotation": anno,
        "Mutation Position": res["gene_position"],
        "Wildtype": res["wildtype_residue"],
        "Mutant": res["mutant_residue"],
        "LogLikelihood (WT)": res["log_likelihood_wt"],
        "LogLikelihood (Mut)": res["log_likelihood_mut"],
        "Delta LLR (Score)": res["zero_shot_llr_score"],
        "Pathogenicity Probability": f"{res['pathogenicity_prob']:.2%}",
        "Clinical Prediction": res["prediction"]
    }])
    
    is_path = "Pathogenic" in res["prediction"]
    color = "#dc2626" if is_path else "#16a34a"
    bg_color = "#fee2e2" if is_path else "#dcfce7"
    
    banner = f"<div style='padding:16px; border-radius:8px; background-color:{bg_color}; border:1px solid {color}40; border-left:6px solid {color};'>" \
             f"<h3 style='margin:0 0 6px 0; color:{color}; font-size:18px;'>Prediction: {res['prediction']}</h3>" \
             f"<p style='margin:0; font-size:14px; color:#1e293b;'><b>Pathogenicity Risk:</b> {res['pathogenicity_prob']:.2%} &nbsp;|&nbsp; <b>Confidence:</b> {res['confidence_percent']}% &nbsp;|&nbsp; <b>Evolutionary Disruption (Delta LLR):</b> {res['zero_shot_llr_score']:+.4f}</p>" \
             f"</div>"
             
    return (
        banner,
        res["pathogenicity_prob"],
        res["zero_shot_llr_score"],
        res["site_entropy"],
        summary_df
    )

def _evaluate_all():
    rows = []
    y_true = []
    y_scores = []
    y_pred = []
    for k, v in PRESETS.items():
        gene, anno, wt, mut, acc_id, clin_sig = v
        res = scorer.score_sequence_pair(wt, mut)
        true_lbl = 0 if "Benign" in k else 1
        pred_lbl = 1 if res["zero_shot_llr_score"] >= 1.5 else 0
        y_true.append(true_lbl)
        y_scores.append(res["zero_shot_llr_score"])
        y_pred.append(pred_lbl)
        outcome = (
            "TP" if true_lbl == 1 and pred_lbl == 1
            else "FP" if true_lbl == 0 and pred_lbl == 1
            else "FN" if true_lbl == 1 and pred_lbl == 0
            else "TN"
        )
        rows.append({
            "Gene": gene,
            "Annotation": anno,
            "ClinVar Accession": acc_id,
            "ClinVar Label": clin_sig,
            "Predicted": res["prediction"],
            "Outcome": outcome,
            "Delta LLR Score": res["zero_shot_llr_score"],
            "Pathogenicity Prob": f"{res['pathogenicity_prob']:.2%}",
        })
    df_all = pd.DataFrame(rows)
    y_true_arr = np.array(y_true)
    y_scores_arr = np.array(y_scores)
    y_pred_arr = np.array(y_pred)
    acc = (y_true_arr == y_pred_arr).mean() * 100
    roc_auc = roc_auc_score(y_true_arr, y_scores_arr)
    pr_auc = average_precision_score(y_true_arr, y_scores_arr)
    rec = recall_score(y_true_arr, y_pred_arr, zero_division=0) * 100
    prec = precision_score(y_true_arr, y_pred_arr, zero_division=0) * 100
    f1 = f1_score(y_true_arr, y_pred_arr, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr).ravel()
    spec = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0
    metrics_summary = (
        f"### ClinVar Masked-Marginal Benchmark Summary ({len(rows)} Verified Variants)\n"
        f"- **ROC-AUC:** **{roc_auc:.4f}** | **PR-AUC:** **{pr_auc:.4f}**\n"
        f"- **At default $\\Delta\\text{{LLR}} \\ge 1.5$:** Accuracy **{acc:.1f}%**, Sensitivity **{rec:.1f}%**, Specificity **{spec:.1f}%**, Precision **{prec:.1f}%**, F1 **{f1:.4f}**\n"
        f"- **Confusion Matrix:** `TP={tp}`, `FP={fp}`, `FN={fn}`, `TN={tn}`\n"
        f"- **Foundation Model:** `facebook/esm2_t6_8M_UR50D` (Meta ESM-2 Transformer, research use only)"
    )
    return metrics_summary, df_all

if has_spaces:
    analyze_variant = spaces.GPU(_predict_single)
    run_batch_benchmark = spaces.GPU(_evaluate_all)
else:
    analyze_variant = _predict_single
    run_batch_benchmark = _evaluate_all

def load_preset(choice):
    if choice in PRESETS:
        g, a, w, m, _, _ = PRESETS[choice]
        return g, a, w, m
    return "TP53", "p.Arg175His", "", ""

with gr.Blocks(title="VariantLLM | Clinical Variant Effect Prediction Engine") as demo:
    gr.Markdown("# VariantLLM: Variant Effect Prediction Engine")
    gr.Markdown("Zero-shot masked-marginal evolutionary scoring powered by **Meta ESM-2 (`esm2_t6_8M_UR50D`)**. *For research use only.*")
    
    with gr.Tabs():
        with gr.Tab("Single Variant In Silico Scorer"):
            with gr.Row():
                with gr.Column(scale=1):
                    preset_dd = gr.Dropdown(
                        label="Select Verified ClinVar Missense Variant",
                        choices=list(PRESETS.keys()),
                        value=DEFAULT_PRESET
                    )
                    gene_in = gr.Textbox(label="Gene Identifier", value=PRESETS[DEFAULT_PRESET][0])
                    anno_in = gr.Textbox(label="HGVS Mutation Annotation", value=PRESETS[DEFAULT_PRESET][1])
                    wt_in = gr.Textbox(
                        label="Reference (Wildtype) Sequence",
                        value=PRESETS[DEFAULT_PRESET][2],
                        lines=3
                    )
                    mut_in = gr.Textbox(
                        label="Mutant Sequence",
                        value=PRESETS[DEFAULT_PRESET][3],
                        lines=3
                    )
                    predict_btn = gr.Button("Run Foundation Model Scoring", variant="primary")
                    
                with gr.Column(scale=1):
                    pred_out = gr.HTML("<p style='color:#64748b;'>Prediction results will appear here after execution.</p>")
                    prob_out = gr.Slider(minimum=0.0, maximum=1.0, label="Pathogenicity Probability Index", interactive=False)
                    llr_out = gr.Number(label="Zero-Shot Log-Likelihood Ratio (Delta LLR)")
                    entropy_out = gr.Number(label="Site Evolutionary Entropy")
                    df_out = gr.Dataframe(label="Residue Mutation Breakdown")
                    
            preset_dd.change(fn=load_preset, inputs=[preset_dd], outputs=[gene_in, anno_in, wt_in, mut_in])
            predict_btn.click(
                fn=analyze_variant,
                inputs=[gene_in, anno_in, wt_in, mut_in],
                outputs=[pred_out, prob_out, llr_out, entropy_out, df_out]
            )

        with gr.Tab("ClinVar Multi-Gene Benchmark Suite"):
            gr.Markdown("### Automated Evaluation Across Validated Human Disease Hotspots (TP53, BRCA1, EGFR, BRAF, KRAS)")
            eval_btn = gr.Button("Execute Live Batch Benchmark Across ClinVar", variant="secondary")
            batch_summary = gr.Markdown("Click button above to evaluate zero-shot foundation model performance across all ClinVar controls.")
            batch_df = gr.Dataframe(label="ClinVar Validation Results")
            eval_btn.click(fn=run_batch_benchmark, inputs=[], outputs=[batch_summary, batch_df])
            
        with gr.Tab("Scientific & Mathematical Architecture"):
            gr.Markdown(r"""
### Masked-Marginal Log-Likelihood Ratio (LLR) Formulation

$$\Delta \text{LLR} = \log P(x_i = \text{wt} \mid X_{-i}) - \log P(x_i = \text{mut} \mid X_{-i})$$

- **Positive ΔLLR (> 1.5)**: The wildtype amino acid is significantly more evolutionarily favored across the phylogenetic tree. The mutation disrupts biophysical stability or catalytic activity → **Pathogenic / Deleterious**.
- **Neutral / Negative ΔLLR (≈ 0 or < 1.5)**: The substitution is evolutionarily tolerated → **Benign / Tolerated**.

### Foundation Architecture
- **Backbone**: Meta AI's `facebook/esm2_t6_8M_UR50D` (6-layer Multi-Head Self-Attention Transformer with Rotary Positional Embeddings).
- **Training Data of Backbone**: Tens of millions of non-redundant natural protein sequences from UniRef50.
- **Clinical Ground Truth**: NCBI ClinVar, COSMIC somatic mutation database, and UniProtKB.
            """)

    gr.Markdown("---")
    gr.Markdown("Developed by **Hardik Sood** (Indian Institute of Technology (BHU), Varanasi) | Open-Source on [GitHub](https://github.com/hardiksood21/variantllm)")

if __name__ == "__main__":
    demo.launch(ssr_mode=False)
