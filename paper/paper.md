---
title: "VariantLLM: An Open-Source Foundation Model Microservice for Zero-Shot Clinical Variant Effect Prediction"
tags:
  - bioinformatics
  - genomics
  - variant effect prediction
  - transformer
  - protein language models
  - ClinVar
authors:
  - name: Hardik Sood
    orcid: 0009-0000-0000-0000
    affiliation: 1
affiliations:
  - name: Department of Pharmaceutical Engineering and Technology, Indian Institute of Technology (BHU), Varanasi, India
    index: 1
date: 07 December 2026
bibliography: paper.bib
---

# Summary

Accurate interpretation of missense single-nucleotide variants (SNVs) remains a central challenge in clinical genomics and precision oncology. Experimental characterization using deep mutational scanning (DMS) or cellular assays remains resource-intensive across the proteome.

Here, we present **`VariantLLM`**, an open-source software package and microservice for zero-shot clinical variant effect prediction. Powered by Meta AI's evolutionary protein language model (`facebook/esm2_t6_8M_UR50D`, 8M parameters), `VariantLLM` evaluates evolutionary sequence constraints via masked-marginal Log-Likelihood Ratio ($\Delta\text{LLR}$) scoring without task-specific supervised training. `VariantLLM` provides a modular PyTorch library, a FastAPI REST microservice, separate Gradio (Hugging Face Spaces) and Streamlit web interfaces, and automated continuous integration workflows. `VariantLLM` is intended for research use only.

# Statement of Need

Clinical variant interpretation pipelines often rely on supervised predictors such as SIFT [@ng2003], PolyPhen-2 [@adzhubei2010], and REVEL [@ioannidis2016], which can be vulnerable to circularity bias when clinical evaluation datasets overlap with training archives. Recent protein foundation models—including zero-shot masked language models such as ESM-1v [@meier2021] and structure-informed predictors such as AlphaMissense [@cheng2023], which combines AlphaFold-style structural and evolutionary representations with weak fine-tuning on population allele frequencies—show that evolutionary protein context captures biophysical constraints without directly supervising on clinical labels.

`VariantLLM` packages zero-shot ESM-2 scoring into an accessible, standardized software stack featuring:

1. **Masked-Marginal Likelihood Scoring**: Explicitly masks the mutated coordinate $i$ and computes $\Delta\text{LLR}$ with automatic 1,022-residue centered windowing for longer proteins.
2. **Microservice Interface**: FastAPI backend with Pydantic request/response schemas.
3. **ClinVar Benchmark Harness**: Reproducible evaluation across 34 verified NCBI ClinVar missense variants mapped to canonical human UniProt sequences across 8 disease-associated genes (*TP53*, *EGFR*, *KRAS*, *BRAF*, *BRCA1*, *PTEN*, *SOD1*, *CFTR*).
4. **Interactive Web Deployment**: Hosted Gradio interface on Hugging Face Spaces (`@spaces.GPU` ZeroGPU-compatible) plus a local Streamlit app.

# Mathematical Formulation

Given a reference protein sequence $X = (x_1, x_2, \dots, x_L)$ and a missense substitution $x_i \to x'_i$ at coordinate $i$, `VariantLLM` masks position $i$ with `<mask>` to form $X_{-i} = (x_1, \dots, x_{i-1}, \texttt{<mask>}, x_{i+1}, \dots, x_L)$ and computes the masked-marginal Log-Likelihood Ratio ($\Delta\text{LLR}$):

$$\Delta \text{LLR}(X, x_i \to x'_i) = \log P(x_i \mid X_{-i}) - \log P(x'_i \mid X_{-i})$$

A heuristic pathogenicity score $P_{\text{path}}$ is computed via a strictly monotonic sigmoid transfer function with fixed package defaults $\tau = 1.5$ and $\gamma = 2.0$ (not fitted to any evaluation benchmark):

$$P_{\text{path}} = \sigma\left(\frac{\Delta\text{LLR} - \tau}{\gamma}\right)$$

Because the sigmoid is monotone, $P_{\text{path}} \ge 0.50$ is identical to $\Delta\text{LLR} \ge 1.5$. Residue entropy $H(i)$ uses the natural logarithm ($\ln$) over the 20 canonical amino acids.

# Validation and Empirical Performance

`VariantLLM` was evaluated on 34 non-conflicting germline missense variants from NCBI ClinVar (19 Pathogenic/Likely pathogenic and 15 Benign/Likely benign) mapped to canonical UniProt sequences across 8 human genes.

| Evaluation Metric | Score | Notes |
|:---|:---:|:---|
| **ROC-AUC** | **0.8000** | 95% bootstrap CI: [0.6286, 0.9439] (2,000 resamples) |
| **PR-AUC** | **0.8783** | 95% bootstrap CI: [0.7436, 0.9670] |
| **Accuracy ($\Delta\text{LLR} \ge 1.5$)** | **70.59%** | $\text{TP}=9, \text{FP}=0, \text{FN}=10, \text{TN}=15$ |
| **Sensitivity / Recall ($\Delta\text{LLR} \ge 1.5$)** | **47.37%** | Conservative cutoff misses 10 of 19 pathogenic variants |
| **Specificity ($\Delta\text{LLR} \ge 1.5$)** | **100.00%** | Rejects all 15 benign/likely benign controls |
| **Precision ($\Delta\text{LLR} \ge 1.5$)** | **100.00%** | 9 of 9 predicted pathogenic variants are true positives |
| **F1-Score / MCC ($\Delta\text{LLR} \ge 1.5$)** | **0.6429 / 0.5331** | At $\Delta\text{LLR} \ge 0.0$: Acc 67.65%, Rec 78.95%, Spec 53.33% |

# Limitations

This release is limited by its small benchmark cohort ($N=34$), the compact 8M-parameter ESM-2 backbone, ESM-2's 1,022-residue context window (requiring centered cropping for *EGFR*, *BRCA1*, and *CFTR*), uncalibrated heuristic cutoff ($\tau = 1.5$), and lack of external predictor baselines on the identical cohort. `VariantLLM` is strictly for research use only.

# Availability and Implementation

`VariantLLM` is distributed under the MIT License at [github.com/hardiksood21/variantllm](https://github.com/hardiksood21/variantllm), with an interactive Gradio demo on Hugging Face Spaces ([huggingface.co/spaces/hardiksood21/variantllm](https://huggingface.co/spaces/hardiksood21/variantllm)).

# References
