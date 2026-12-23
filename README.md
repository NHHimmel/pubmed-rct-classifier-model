# PubMed RCT Sequential Sentence Classification

NLP modeling and comparative evaluation for sequential sentence classification on the **PubMed 20k RCT** biomedical abstract dataset—classifying each sentence in an unstructured randomized controlled trial abstract into `BACKGROUND`, `OBJECTIVE`, `METHODS`, `RESULTS`, or `CONCLUSIONS`.

> Companion inference web app: [PubMed-RCT-Classifier](https://github.com/NHHimmel/PubMed-RCT-Classifier) (Next.js + Hugging Face Serverless Inference)

## Repository Structure

```text
├── Analysis/
│   └── EDA & Preprocessing.ipynb   # Dataset exploration, line-position & context-window feature engineering
├── Models/
│   ├── ML Models.ipynb             # TF-IDF n-gram sweeps with Logistic Regression, Naive Bayes, Random Forest
│   ├── DL-RNN.ipynb                # Recurrent deep learning baseline for sequential sentence modeling
│   └── Transformer-BERT.ipynb      # Fine-tuned BERT-base (PyTorch + Hugging Face Transformers)
└── Report.pdf                      # Full experimental report and comparative analysis
```

## Modeling Progression

1. **Exploratory Analysis & Preprocessing (`Analysis/EDA & Preprocessing.ipynb`)** — Token/sentence length statistics, class distributions, positional metadata (`line_number`, `total_lines`), and neighboring-sentence context (`prev_1`, `prev_2`, `context_text`).
2. **Classical ML Baselines (`Models/ML Models.ipynb`)** — Systematic TF-IDF hyperparameter sweep across n-gram ranges `(1,2)`–`(1,4)` and vocabulary sizes `20k`–`30k` evaluated with Logistic Regression, Naive Bayes, and Random Forest.
3. **Recurrent Neural Network (`Models/DL-RNN.ipynb`)** — Sequence modeling baseline capturing sentence-level semantics.
4. **Transformer Fine-Tuning (`Models/Transformer-BERT.ipynb`)** — Fine-tuned `BERT-base` using PyTorch and Hugging Face `transformers` on the 180,040 training / 30,212 validation / 30,135 test sentence splits.

## Stack

- **Frameworks:** PyTorch, Hugging Face `transformers`, scikit-learn
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
