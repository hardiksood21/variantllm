---
title: VariantLLM
emoji: 🧬
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.26.0
app_file: app.py
pinned: false
license: mit
---

# 🧬 VariantLLM: Clinical Variant Effect Prediction Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24923294.svg)](https://doi.org/10.5281/zenodo.24923294)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces/hardiksood21/variantllm)

An open-source genomic foundation AI software package designed to estimate the pathogenicity, functional consequence, and zero-shot masked-marginal evolutionary fitness scores of human missense variants powered by **Meta's ESM-2 Protein Language Model** (`facebook/esm2_t6_8M_UR50D`). *(For research use only.)*

Developed by **Hardik Sood**.

---

## 🌟 Key Engineering Features

1. **Meta ESM-2 Transformer Foundation Backbone**: Directly integrates `facebook/esm2_t6_8M_UR50D` with centered 1,022-residue windowing for long human proteins.
2. **Zero-Shot Masked-Marginal Evolutionary Scoring**: Explicitly masks the mutated coordinate $i$ and computes:
   $$\Delta \text{LLR} = \log P(x_i = \text{wt} \mid X_{-i}) - \log P(x_i = \text{mut} \mid X_{-i})$$
   Quantifying evolutionary sequence disruption without task-specific supervised training (following *ESM-1v*, Meier et al., 2021).
3. **FastAPI REST Microservice**: Synchronous REST API with Pydantic request/response schemas.
4. **Interactive Web Dashboards**: Hosted Gradio interface on Hugging Face Spaces (ZeroGPU-compatible) and a separate Streamlit app for local/Docker use, preloaded with 34 ClinVar-verified variants across 8 genes (*TP53*, *EGFR*, *KRAS*, *BRAF*, *BRCA1*, *PTEN*, *SOD1*, *CFTR*).
5. **Automated CI/CD**: Complete unit test suite with `pytest` and GitHub Actions workflow.

---

## 🏗️ Repository Architecture

```text
variantllm/
├── .github/
│   └── workflows/
│       └── tests.yml                     # Automated CI/CD workflow
├── app.py                                # Native Gradio Web Application (HF Spaces)
├── app/
│   └── app.py                            # Streamlit Web Application
├── benchmarks/
│   └── evaluate_clinvar.py               # ClinVar Benchmark & Evaluation Suite
├── data/
│   ├── processed/
│   │   ├── clinvar_benchmark_sample.csv  # Curated ClinVar clinical benchmark
│   │   └── clinvar_evaluation_results.csv# Live benchmark metrics
│   └── curate_clinvar_benchmark.py       # Verified ClinVar benchmark curator
├── notebooks/
│   └── train_benchmark.py                # Benchmark training pipeline
├── src/
│   └── variantllm/                       # Core Python Package
│       ├── __init__.py
│       ├── api/
│       │   ├── __init__.py
│       │   └── main.py                   # FastAPI REST API Microservice
│       ├── inference/
│       │   ├── __init__.py
│       │   └── scorer.py                 # ESM-2 Zero-Shot LLR Evolutionary Scorer
│       ├── models/
│       │   ├── __init__.py
│       │   └── variant_transformer.py    # PyTorch Multi-Head Attention Transformer
│       ├── tokenization/
│       │   ├── __init__.py
│       │   └── genomic_tokenizer.py      # k-mer & Character Genomic Tokenizers
│       └── training/
│           ├── __init__.py
│           ├── dataset.py                # PyTorch Dataset Loader
│           └── trainer.py                # Focal Loss & Cosine Annealing Trainer
├── tests/
│   ├── test_api.py                       # FastAPI endpoint test suite
│   ├── test_inference.py                 # ESM-2 zero-shot scoring test suite
│   ├── test_model.py                     # Transformer forward pass test suite
│   └── test_tokenizer.py                 # Tokenizer encoding test suite
├── LICENSE                               # MIT License
├── pyproject.toml                        # Modern Python package configuration
├── README.md                             # Project documentation & HF Space Header
└── requirements.txt                      # Project dependencies
```

---

## 🚀 Quick Start

### 1. Installation
```bash
git clone https://github.com/hardiksood21/variantllm.git
cd variantllm
pip install -e .
```

### 2. Run Test Suite
```bash
pytest tests/ -v
```

### 3. Run ClinVar Benchmark Evaluation
```bash
python benchmarks/evaluate_clinvar.py
```

### 4. Launch Interactive Gradio Web App
```bash
python app.py
```

### 5. Launch FastAPI REST Service
```bash
uvicorn variantllm.api.main:app --reload --port 8000
```

---

## 🔬 Benchmark Performance on ClinVar Multi-Disease Cohort

Evaluated with true `<mask>` masked-marginal scoring across **34 verified NCBI ClinVar germline missense variants** (19 Pathogenic/Likely pathogenic and 15 Benign/Likely benign) mapped to canonical reviewed human UniProt sequences across 8 genes (*TP53*, *EGFR*, *KRAS*, *BRAF*, *BRCA1*, *PTEN*, *SOD1*, *CFTR*):

| Metric | Score | Notes |
|---|:---:|---|
| **ROC-AUC** | **0.8000** | 95% bootstrap CI: `[0.6286, 0.9439]` (2,000 resamples) |
| **PR-AUC** | **0.8783** | 95% bootstrap CI: `[0.7436, 0.9670]` |
| **At default `ΔLLR >= 1.5`** | **70.59% Acc** | Specificity `100.00%` (15/15), Precision `100.00%` (9/9), Recall `47.37%` (9/19), F1 `0.6429`, MCC `0.5331` |
| **At `ΔLLR >= 0.0` (sensitivity check)** | **67.65% Acc** | Recall `78.95%` (15/19), Specificity `53.33%` (8/15), Precision `68.18%`, F1 `0.7317`, MCC `0.3354` |

> *Research use only. Not validated for clinical diagnosis or patient care.*

## 📄 Research Paper & Citation

If you use **VariantLLM** or its zero-shot scoring engine in your research, please cite our open-access preprint:

> **Sood, H.** (2026). *VariantLLM: An Open-Source Foundation Model Microservice for Zero-Shot Clinical Variant Effect Prediction*. CERN Zenodo.  
> **DOI:** [10.5281/zenodo.24923294](https://doi.org/10.5281/zenodo.24923294)

### BibTeX
```bibtex
@article{sood2026variantllm,
  author    = {Hardik Sood},
  title     = {VariantLLM: An Open-Source Foundation Model Microservice for Zero-Shot Clinical Variant Effect Prediction},
  journal   = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.24923294},
  url       = {https://doi.org/10.5281/zenodo.24923294}
}
```

---

## 📜 License

Distributed under the **MIT License**. Created by [Hardik Sood](https://github.com/hardiksood21) (Indian Institute of Technology (BHU), Varanasi).
