# Explainable Retrieval-Augmented Cybersecurity Assistant for Network Threat Detection

An end-to-end network intrusion detection and threat analysis platform that combines **Machine Learning / Deep Learning**, **Explainable AI (SHAP/LIME)**, and a **Retrieval-Augmented Generation (RAG)** cybersecurity assistant with an interactive monitoring dashboard.

---

## Project Overview

Traditional intrusion detection models often flag malicious traffic as black-box alerts without context. This project aims to:

* **Detect & Classify Threats:** Distinguish benign network activity from known attack families and flag abnormal/zero-day behavior using supervised and unsupervised models.
* **Explain Every Alert (XAI):** Highlight the exact network traffic features driving each prediction using SHAP and LIME.
* **Deliver Contextual Guidance (RAG):** Pass structured alert outputs and top feature drivers into a RAG assistant grounded in cybersecurity knowledge bases (e.g., MITRE ATT&CK, NIST SP 800-61, CVE/NVD summaries) to explain attacks and suggest mitigation steps.
* **Visualize & Report:** Support threat severity assessment, historical trend analysis, interactive Q&A, and automated security report generation through a dashboard.

---

## System Architecture

1. **Data Ingestion & Preprocessing** — Cleaning, categorical encoding (`handle_unknown='ignore'`), train-only scaling, leakage removal, and class-imbalance handling while keeping train/test partitions strictly isolated.
2. **ML/DL Detection & Anomaly Engine** — Supervised multi-class and binary classifiers (XGBoost, Random Forest, 1D-CNN/BiLSTM) paired with anomaly detection (Isolation Forest / Autoencoder) and severity scoring.
3. **Explainability Layer (XAI)** — Per-alert feature attribution using SHAP and LIME.
4. **RAG Cybersecurity Assistant** — Vector-indexed security knowledge base queried with the predicted threat class and top SHAP feature drivers.
5. **Interactive Dashboard & Reporting** — Alert logs, severity breakdowns, feature attribution charts, historical analysis, RAG chat panel, and automated PDF/HTML reports.

---

## Benchmark Datasets

Raw and processed datasets are **excluded from version control** via `.gitignore`. The two benchmarks are kept in separate directories for isolated evaluation and transfer testing.

| Dataset | Role | Official Partitions | Key Details |
| :--- | :--- | :--- | :--- |
| **NSL-KDD** | Primary Benchmark | `KDDTrain+.txt` (125,973 rows)<br>`KDDTest+.txt` (22,544 rows)<br>`KDDTest-21.txt` (11,850 rows) | 41 raw features (3 categorical, 38 numerical) + `attack_label` + `difficulty_level`. Subtypes mapped to 5 families: `Benign`, `DoS`, `Probe`, `R2L`, `U2R`. |
| **UNSW-NB15** | Secondary / Transfer Benchmark | Official Train (175,341 rows)<br>Official Test (82,332 rows) | Modern network traffic across 9 attack categories plus `Normal` (45 columns per split CSV; `NUSW-NB15_features.csv` documents the 49-feature schema). |

> **UNSW-NB15 Kaggle Filename Note:** In the `mrwellsdavid/unsw-nb15` Kaggle archive, the two split filenames are swapped (`UNSW_NB15_testing-set.csv` holds the 175,341-row official training split, and `UNSW_NB15_training-set.csv` holds the 82,332-row official testing split). The verification script assigns them by partition size rather than filename.

For full split rules, target definitions, metadata exclusion rules (`difficulty_level` and `id`), and zero-day test-only subtypes, see [`docs/DATA_PROTOCOL.md`](docs/DATA_PROTOCOL.md).

---

## Repository Structure

```text
Explainable-Retrieval-Augmented-Cybersecurity-Assistant-for-Network-Threat-Detection/
├── data/
│   ├── raw/
│   │   ├── nsl_kdd/                     # KDDTrain+.txt, KDDTest+.txt, KDDTest-21.txt (git-ignored)
│   │   └── unsw_nb15/                   # Split CSVs + feature/event dictionaries (git-ignored)
│   └── processed/                       # Encoded/scaled arrays & fitted preprocessors (git-ignored)
├── docs/
│   ├── DATA_PROTOCOL.md                 # Label mapping, split rules, and isolation policy
│   ├── week01_data_audit.md             # Generated Week 01 dataset verification audit
│   ├── week02_preprocessing_audit.md    # Generated Week 02 preprocessing & leakage audit
│   └── week03_eda_audit.md              # Generated Week 03 imbalance & distribution shift audit
├── notebooks/                           # Exploratory analysis and prototyping notebooks
├── scripts/
│   ├── week01_verify_data.py            # Dataset inspection, label mapping, and audit generator
│   ├── week02_preprocess_data.py        # Categorical encoding, train-only scaling, and leakage audit runner
│   └── eda_week03.py                    # Attack family imbalance, traffic distributions, and shift audit
├── src/
│   ├── data/
│   │   ├── __init__.py                  # Package marker
│   │   └── preprocess.py                # Reusable ColumnTransformer preprocessing & audit pipeline
│   ├── models/                          # Supervised classifiers and anomaly detectors
│   ├── xai/                             # SHAP / LIME explanation modules
│   ├── rag/                             # Knowledge base ingestion and RAG assistant
│   └── dashboard/                       # Interactive UI and reporting
├── reports/
│   └── figures/
│       └── week03/                      # Exported 300 DPI EDA distribution & coverage plots
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Libraries / Tools |
| :--- | :--- |
| **Data & ML** | Python, Pandas, NumPy, Scikit-learn, XGBoost, Imbalanced-learn |
| **Deep Learning** | PyTorch or TensorFlow/Keras |
| **Explainability (XAI)** | SHAP, LIME |
| **RAG Pipeline** | LangChain / LlamaIndex, FAISS or ChromaDB, `sentence-transformers` |
| **LLM Backbone** | Gemini / OpenAI API or local open-source model via Ollama |
| **Dashboard & Reports** | Streamlit (or React + FastAPI), Plotly, Matplotlib, ReportLab / WeasyPrint |

---

## Getting Started

### 1. Clone the Repository & Create Environment

```bash
git clone https://github.com/chandresh9090/Explainable-Retrieval-Augmented-Cybersecurity-Assistant-for-Network-Threat-Detection.git
cd Explainable-Retrieval-Augmented-Cybersecurity-Assistant-for-Network-Threat-Detection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Place Benchmark Datasets

* **NSL-KDD:** Place `KDDTrain+.txt`, `KDDTest+.txt`, and `KDDTest-21.txt` inside `data/raw/nsl_kdd/`.
* **UNSW-NB15 (optional transfer benchmark):** Extract `UNSW_NB15_testing-set.csv`, `UNSW_NB15_training-set.csv`, `NUSW-NB15_features.csv`, and `UNSW-NB15_LIST_EVENTS.csv` from Kaggle (`mrwellsdavid/unsw-nb15`) into `data/raw/unsw_nb15/`. Skip the large raw shards (`UNSW-NB15_1` to `UNSW-NB15_4`).

### 3. Run the Week 01 Verification Script

```bash
python scripts/week01_verify_data.py
```

This validates both datasets independently, checks for unmapped attack labels and duplicate rows, detects zero-variance features, handles the swapped UNSW-NB15 filenames, and writes the report to [`docs/week01_data_audit.md`](docs/week01_data_audit.md).

### 4. Run the Week 02 Preprocessing & Leakage Audit Pipeline

```bash
python scripts/week02_preprocess_data.py
```

This uses `src/data/preprocess.py` to:

* Drop leakage-prone metadata and identifiers (`difficulty` for NSL-KDD; `id` and `attack_cat` for UNSW-NB15) before fitting.
* One-hot encode categorical fields (`protocol_type`, `service`, `flag` / `proto`, `service`, `state`) with `handle_unknown="ignore"` so unseen test categories are safely mapped to all-zeros.
* Scale numeric features with `StandardScaler` fit **strictly on training splits**.
* Save compressed `.npz` arrays and fitted `.joblib` preprocessors to `data/processed/` (git-ignored) and write verification results to [`docs/week02_preprocessing_audit.md`](docs/week02_preprocessing_audit.md).

### 5. Run the Week 03 EDA & Distribution Shift Audit

```bash
python scripts/eda_week03.py
```

This reads directly from the raw train/test files (prior to dropping `attack_cat` or scaling) to:

* Plot attack family raw counts (log scale) and normalized train/test proportion shifts.
* Plot `log1p`-scaled connection duration and traffic-volume (`src_bytes`/`dst_bytes` and `sbytes`/`dbytes`) distributions with two-sample Kolmogorov–Smirnov (KS) shift statistics.
* Compare train/test category coverage across protocol, service, and flag/state columns to flag unseen test categories.
* Export 6 figures to `reports/figures/week03/` and write the full report to [`docs/week03_eda_audit.md`](docs/week03_eda_audit.md).

---

## Week 02 Preprocessing Summary

| Dataset | Dropped Columns | Encoded Categoricals | Scaled Numerics | Unseen Test Categories | Output Shapes (Train / Test) | Target Attack Rate (Train / Test) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NSL-KDD** | `difficulty` | `protocol_type`, `service`, `flag` | 38 | None | `(125973, 122)` / `(22544, 122)` | `0.4654` / `0.5692` |
| **UNSW-NB15** | `attack_cat`, `id` | `proto`, `service`, `state` | 39 | `proto`: `['icmp', 'rtp']`<br>`state`: `['eco', 'no', 'par', 'urn']` | `(82332, 190)` / `(175341, 190)` | `0.5506` / `0.6806` |

Both datasets pass zero-NaN/Inf checks with `max |mean| = 0.000000` and `max |std - 1| = 0.000000` across non-constant scaled training numeric features.

---

## Week 03 EDA & Distribution Shift Summary

| Dataset | Figures Generated | Key Audits Documented | Report |
| :--- | :--- | :--- | :--- |
| **NSL-KDD** | Family counts, `duration`/`src_bytes`/`dst_bytes` shift, `protocol_type`/`service`/`flag` coverage | Rare classes (`<1%` or `<100` train samples), KS shift stats, unseen test categories | [`docs/week03_eda_audit.md`](docs/week03_eda_audit.md) |
| **UNSW-NB15** | Family counts, `dur`/`sbytes`/`dbytes` shift, `proto`/`service`/`state` coverage | Rare classes (`<1%` or `<100` train samples), KS shift stats, unseen test categories (`proto`, `state`) | [`docs/week03_eda_audit.md`](docs/week03_eda_audit.md) |

---

## Progress Log

* \[x\] **Week 01:** Repository setup, NSL-KDD & UNSW-NB15 acquisition, label mapping, split protocol documentation, and automated audit script.
* \[x\] **Week 02:** Categorical encoding with unknown-category handling, train-only numeric scaling, leakage-prone attribute removal, processed artifact export, and automated preprocessing audit.
* \[x\] **Week 03:** Attack family imbalance visualization, traffic-volume & duration distribution shift analysis (KS tests), train/test category coverage comparison, and rare-class audit prior to model fitting.

---

## References

1. Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). *A Detailed Analysis of the KDD CUP 99 Data Set.* IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA).
2. Moustafa, N., & Slay, J. (2015). *UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems.* Military Communications and Information Systems Conference (MilCIS).