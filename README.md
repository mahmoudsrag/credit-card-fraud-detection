# Credit Card Fraud Detection

Machine-learning project that flags fraudulent card transactions. It compares two supervised classifiers and one unsupervised anomaly detector, then serves the chosen model through a Streamlit interface.

**Stack:** Python · scikit-learn · pandas · Streamlit

---

## The problem

Fraud is rare. In the public dataset used here, roughly 0.17% of transactions are fraudulent, so a model that predicts "legitimate" every time looks 99.8% accurate and is useless. The work is therefore about **recall on the fraud class** and about choosing a decision threshold, not about raw accuracy.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group, Université Libre de Bruxelles):

- 284,807 transactions made by European cardholders over two days.
- 492 frauds (0.172%).
- Features `V1`–`V28` are the output of a PCA transformation; `Time` and `Amount` are the only raw columns. `Class` is the label.

Download `creditcard.csv` and place it in `data/creditcard.csv`. The file is git-ignored on purpose; it is not redistributed here.

## Approach

1. **Cleaning** — drop duplicated rows, drop rows without a label, impute remaining numeric gaps with the column median, drop the raw `Time` counter.
2. **Split** — stratified 80/20 train/test split so the rare fraud class appears in both sets.
3. **Models**
   - **Logistic Regression** with `class_weight="balanced"` and feature scaling. Fast, interpretable baseline.
   - **Random Forest** with balanced subsampling. Captures non-linear interactions between the PCA components.
   - **Isolation Forest** as an unsupervised baseline: it never sees labels and scores how easy a point is to isolate, which is a useful contrast to the supervised results.
4. **Evaluation** — ROC-AUC, average precision (PR-AUC, the more honest metric for a 0.17% positive class), per-class classification report and confusion matrix, saved to `reports/`.

## Project structure

```
.
├── train.py            # data prep, training, evaluation
├── app.py              # Streamlit scoring interface
├── requirements.txt
├── data/               # creditcard.csv goes here (git-ignored)
├── models/             # fitted pipelines, written by train.py (git-ignored)
└── reports/            # evaluation.json + classification reports (git-ignored)
```

## Getting started

```bash
git clone https://github.com/mahmoudsrag/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# put creditcard.csv in data/ first
python train.py --data data/creditcard.csv
streamlit run app.py
```

`train.py` writes `models/logistic_regression.joblib`, `models/random_forest.joblib`, `models/isolation_forest.joblib` and the metrics under `reports/`. The app reads those files; the threshold slider lets you trade precision for recall at scoring time.

## Evaluation

The numbers are not hard-coded here: run `python train.py --data data/creditcard.csv` to reproduce them. The script writes `reports/evaluation.json` and `reports/classification_reports.txt`, which contain:

| Model | ROC-AUC | Average precision | Fraud recall | Fraud precision |
|---|---|---|---|---|
| Logistic Regression | _run `train.py`_ | _run `train.py`_ | _run `train.py`_ | _run `train.py`_ |
| Random Forest | _run `train.py`_ | _run `train.py`_ | _run `train.py`_ | _run `train.py`_ |
| Isolation Forest | _run `train.py`_ | _run `train.py`_ | _run `train.py`_ | _run `train.py`_ |

What to look for when you run it: average precision, not accuracy, is the headline number; the confusion matrix shows how many frauds each model misses at the default 0.5 threshold, and the threshold in `app.py` is where a real deployment would tune the cost of a missed fraud against the cost of a false alarm.

## What I would do next

- Time-based validation instead of a random split, since fraud patterns drift.
- Class-weighted gradient boosting (XGBoost/LightGBM) as a stronger tabular baseline.
- Cost-sensitive threshold selection driven by an explicit false-negative cost.

## License

MIT — see [LICENSE](LICENSE).
