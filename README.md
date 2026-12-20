# Olist review prediction

Machine learning project: **predict if an e-commerce order will get a good review (4-5 stars) or a bad one (1-3 stars)**, using the Olist Brazilian e-commerce dataset.

- **Learning type:** supervised (the data is labeled with `review_score`)
- **Problem type:** binary classification
- **Algorithms (scikit-learn):** Logistic Regression, Decision Tree, Random Forest
- **Evaluation:** train / validation / test split, accuracy, precision, recall, F1, ROC-AUC, confusion matrix
- **Extras:** feature engineering, hyperparameter tuning on a validation set, Streamlit web app

## Repo structure

```
olist-review-prediction/
├── notebooks/olist_review_prediction.ipynb   main notebook (run this first)
├── app.py                                    Streamlit app (bonus: deployment)
├── scripts/make_sample_data.py               makes FAKE data to test quickly
├── data/                                     put the real CSV files here
├── models/                                   model.pkl + meta.json (created by the notebook)
├── docs/EXAM_GUIDE.md                        concepts + questions the examiner may ask
└── requirements.txt
```

## Option A: Google Colab (recommended for the exam)

1. Download the dataset from Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. In Google Drive create a folder `olist` and put the CSV files inside (`My Drive/olist`).
3. Upload `notebooks/olist_review_prediction.ipynb` to Colab (File > Upload notebook).
4. Run all cells (Runtime > Run all) and allow access to Drive when asked.
5. The notebook saves `model.pkl`, `meta.json` and `merged_clean.csv` in `My Drive/olist/output`.

If your Drive folder has another name, change `DATA_DIR` and `OUT_DIR` in the setup cell.

## Option B: on your computer

```bash
pip install -r requirements.txt
pip install jupyter

# put the real CSV files in data/   (or test first with fake data, see below)
cd notebooks
jupyter notebook olist_review_prediction.ipynb
```

### Test quickly with fake data

```bash
python scripts/make_sample_data.py                  # creates data/sample/
cd notebooks
OLIST_DATA_DIR=../data/sample jupyter notebook olist_review_prediction.ipynb
```
(On Windows PowerShell: `$env:OLIST_DATA_DIR="../data/sample"` before starting jupyter.)
The fake data only checks that the code works. Do not present its results.

## Run the Streamlit app

1. Copy `model.pkl` and `meta.json` (from the notebook output) into the `models/` folder.
2. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Fill the form (delivery times, price, payment...) and click **Predict**.

### Deploy for free (bonus points)

1. Push this repo to GitHub (include `models/model.pkl`, `models/meta.json`, `app.py`, `requirements.txt`).
2. Go to https://share.streamlit.io, sign in with GitHub, choose the repo and `app.py`, click **Deploy**.
3. If it is too much for the exam day, show screenshots of the app instead.

## Work split for 3 people (example)

| Person | Part |
|---|---|
| 1 | Sections 1-4: loading, merging, cleaning, features |
| 2 | Sections 5-7: EDA, split, models, hyperparameters |
| 3 | Sections 8-10 + app: evaluation, comparison, saving, Streamlit |

Everyone must understand **all** the notebook. Read `docs/EXAM_GUIDE.md` together.
