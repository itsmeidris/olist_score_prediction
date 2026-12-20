# Models folder

The notebook (step 10) creates two files. Copy them here so the app can find them:

- `model.pkl`  the trained pipeline (preprocessing + best model)
- `meta.json`  feature lists, allowed categories, metrics (used by the app form)

Without these two files, `streamlit run app.py` shows an error asking you to run the notebook first.
