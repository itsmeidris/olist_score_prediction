"""
Streamlit app: predict if an Olist order will get a GOOD review (4-5 stars).

Run locally:   streamlit run app.py
It needs two files created by the notebook (step 10):
    models/model.pkl   models/meta.json
"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "models"))

st.set_page_config(page_title="Olist review predictor", page_icon="📦", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        meta = json.load(f)
    return model, meta


st.title("📦 Olist review predictor")
st.caption("Will this order get a good review (4-5 stars) or a bad one (1-3 stars)?")

try:
    model, meta = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run the notebook first (step 10), then copy `model.pkl` and "
             "`meta.json` into the `models/` folder.")
    st.stop()

defaults, options = meta["defaults"], meta["options"]
tab_predict, tab_results, tab_about = st.tabs(["Predict", "Model results", "About"])

# ------------------------------------------------------------------ PREDICT
with tab_predict:
    with st.form("order_form"):
        st.subheader("Delivery")
        c1, c2 = st.columns(2)
        estimated_days = c1.number_input("Promised delivery time (days)", 1.0, 120.0,
                                         float(round(defaults["estimated_days"])), 1.0)
        delivery_days = c2.number_input("Real delivery time (days)", 1.0, 200.0,
                                        float(round(defaults["delivery_days"])), 1.0)

        st.subheader("Order")
        c1, c2, c3 = st.columns(3)
        price = c1.number_input("Price (R$)", 1.0, 20000.0, float(round(defaults["price"], 2)), 5.0)
        freight_value = c2.number_input("Freight (R$)", 0.0, 2000.0,
                                        float(round(defaults["freight_value"], 2)), 1.0)
        n_items = c3.number_input("Number of items", 1, 30, int(round(defaults["n_items"])), 1)

        st.subheader("Product")
        c1, c2, c3 = st.columns(3)
        weight = c1.number_input("Weight (g)", 0.0, 50000.0, float(round(defaults["product_weight_g"])), 50.0)
        volume = c2.number_input("Volume (cm³)", 0.0, 300000.0,
                                 float(round(defaults["product_volume_cm3"])), 500.0)
        photos = c3.number_input("Photos", 1, 20, int(round(defaults["product_photos_qty"])), 1)
        category = st.selectbox("Category", options["category_group"])

        st.subheader("Payment and customer")
        c1, c2, c3 = st.columns(3)
        payment_type = c1.selectbox("Payment type", options["payment_type"])
        installments = c2.number_input("Installments", 1, 24, int(round(defaults["payment_installments"])), 1)
        state = c3.selectbox("Customer state", options["customer_state"])

        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        delay_days = delivery_days - estimated_days
        row = pd.DataFrame([{
            "price": price,
            "freight_value": freight_value,
            "freight_ratio": freight_value / price if price > 0 else 0.0,
            "n_items": n_items,
            "delivery_days": delivery_days,
            "estimated_days": estimated_days,
            "delay_days": delay_days,
            "product_weight_g": weight,
            "product_volume_cm3": volume,
            "product_photos_qty": photos,
            "payment_installments": installments,
            "payment_type": payment_type,
            "customer_state": state,
            "category_group": category,
        }])[meta["num_features"] + meta["cat_features"]]   # same column order as in training

        p_good = float(model.predict_proba(row)[0, 1])
        st.divider()
        if p_good >= 0.5:
            st.success(f"✅ Likely a GOOD review  ({p_good:.0%} probability)")
        else:
            st.error(f"⚠️ Likely a BAD review  ({1 - p_good:.0%} probability)")
        st.progress(p_good, text=f"Probability of a good review: {p_good:.0%}")

        if delay_days > 0:
            st.info(f"The order arrives **{delay_days:.0f} day(s) late**. Late delivery is the strongest "
                    "signal of a bad review in the data.")
        else:
            st.info(f"The order arrives **{-delay_days:.0f} day(s) early or on time**.")

# ------------------------------------------------------------------ RESULTS
with tab_results:
    st.subheader(f"Selected model: {meta['best_model']}")
    st.write("Chosen on the validation set. Hyperparameters:", meta["best_params"])
    table = pd.DataFrame(meta["test_metrics"]).T.round(3)
    st.write("Metrics on the **test set** (data never seen during training):")
    st.dataframe(table, width="stretch")
    st.bar_chart(table[["Accuracy", "Macro F1", "ROC-AUC"]])

# ------------------------------------------------------------------ ABOUT
with tab_about:
    st.markdown(f"""
**Data:** Olist Brazilian e-commerce, {meta['n_orders']:,} delivered orders with a review
({meta['good_review_share']:.0%} good reviews).

**Type of problem:** supervised learning, binary classification (good review = 4-5 stars).

**Pipeline:** preprocessing (median imputation, scaling, one-hot encoding) + model, saved with `joblib`.

**Algorithms compared:** Logistic Regression, Decision Tree, Random Forest (scikit-learn).
""")
