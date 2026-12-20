"""
Generate a SMALL FAKE dataset with the same file names and columns as the real
Olist Brazilian e-commerce dataset. Use it only to test the notebook and the app
quickly. For the real project, download the real data from Kaggle:
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Usage:
    python scripts/make_sample_data.py                 # writes to data/sample
    python scripts/make_sample_data.py --out data/sample --n 8000
"""
import argparse
import os
import uuid

import numpy as np
import pandas as pd

STATES = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "PE", "CE", "ES"]
STATE_P = [0.42, 0.13, 0.12, 0.06, 0.06, 0.04, 0.04, 0.03, 0.03, 0.03, 0.02, 0.02]
CATEGORIES = [
    "cama_mesa_banho", "beleza_saude", "esporte_lazer", "informatica_acessorios",
    "moveis_decoracao", "utilidades_domesticas", "relogios_presentes", "telefonia",
    "automotivo", "brinquedos", "cool_stuff", "perfumaria", "livros_interesse_geral",
]
CATEGORY_EN = [
    "bed_bath_table", "health_beauty", "sports_leisure", "computers_accessories",
    "furniture_decor", "housewares", "watches_gifts", "telephony",
    "auto", "toys", "cool_stuff", "perfumery", "books_general_interest",
]
FMT = "%Y-%m-%d %H:%M:%S"


def fmt(series):
    """Datetime series -> string like the real CSVs (NaT stays empty)."""
    return series.dt.strftime(FMT)


def make(n_orders, seed):
    rng = np.random.default_rng(seed)
    uid = lambda: uuid.UUID(int=int(rng.integers(0, 2**63)) << 64 | int(rng.integers(0, 2**63))).hex

    # ---------- customers (one customer_id per order, like Olist) ----------
    customer_ids = [uid() for _ in range(n_orders)]
    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "customer_unique_id": [uid() for _ in range(n_orders)],
        "customer_zip_code_prefix": rng.integers(1000, 99999, n_orders),
        "customer_city": "city",
        "customer_state": rng.choice(STATES, n_orders, p=STATE_P),
    })

    # ---------- products ----------
    n_prod = 600
    product_ids = [uid() for _ in range(n_prod)]
    products = pd.DataFrame({
        "product_id": product_ids,
        "product_category_name": rng.choice(CATEGORIES, n_prod),
        "product_name_lenght": rng.integers(20, 70, n_prod),
        "product_description_lenght": rng.integers(100, 2000, n_prod),
        "product_photos_qty": rng.integers(1, 8, n_prod),
        "product_weight_g": rng.lognormal(6.8, 0.9, n_prod).round(),
        "product_length_cm": rng.integers(10, 80, n_prod),
        "product_height_cm": rng.integers(2, 50, n_prod),
        "product_width_cm": rng.integers(8, 60, n_prod),
    })
    # a few missing values, like the real data
    miss = rng.choice(n_prod, 12, replace=False)
    products.loc[miss, ["product_category_name", "product_weight_g"]] = np.nan

    # ---------- orders ----------
    order_ids = [uid() for _ in range(n_orders)]
    start = pd.Timestamp("2017-01-01")
    purchase = start + pd.to_timedelta(rng.integers(0, 600 * 24 * 3600, n_orders), unit="s")
    estimated_days = rng.uniform(14, 40, n_orders)
    estimated = purchase + pd.to_timedelta(estimated_days, unit="D")

    late = rng.random(n_orders) < 0.08
    early = rng.uniform(1, 15, n_orders)
    delay = rng.uniform(1, 15, n_orders)
    actual_days = np.where(late, estimated_days + delay, np.maximum(2, estimated_days - early))
    delivered_customer = purchase + pd.to_timedelta(actual_days, unit="D")
    approved = purchase + pd.to_timedelta(rng.integers(300, 7 * 3600, n_orders), unit="s")
    carrier = approved + pd.to_timedelta(rng.uniform(0.5, 4, n_orders), unit="D")

    status = rng.choice(["delivered", "shipped", "canceled", "unavailable"], n_orders,
                        p=[0.965, 0.015, 0.015, 0.005])
    not_delivered = status != "delivered"
    delivered_customer = pd.Series(delivered_customer)
    delivered_customer[not_delivered] = pd.NaT
    # a few delivered orders with a missing delivery date (real data has some)
    glitch = rng.choice(np.where(~not_delivered)[0], max(3, n_orders // 2000), replace=False)
    delivered_customer[glitch] = pd.NaT

    orders = pd.DataFrame({
        "order_id": order_ids,
        "customer_id": customer_ids,
        "order_status": status,
        "order_purchase_timestamp": fmt(pd.Series(purchase)),
        "order_approved_at": fmt(pd.Series(approved)),
        "order_delivered_carrier_date": fmt(pd.Series(carrier)),
        "order_delivered_customer_date": fmt(delivered_customer),
        "order_estimated_delivery_date": fmt(pd.Series(estimated)),
    })

    # ---------- order items ----------
    rows = []
    n_items_per_order = rng.choice([1, 2, 3], n_orders, p=[0.88, 0.09, 0.03])
    for oid, k in zip(order_ids, n_items_per_order):
        for i in range(1, k + 1):
            rows.append((oid, i, product_ids[rng.integers(0, n_prod)], uid(), "2017-06-01 10:00:00",
                         round(float(rng.lognormal(4.3, 0.8)), 2),
                         round(float(rng.uniform(5, 40)), 2)))
    items = pd.DataFrame(rows, columns=["order_id", "order_item_id", "product_id", "seller_id",
                                        "shipping_limit_date", "price", "freight_value"])

    # ---------- payments ----------
    agg = items.groupby("order_id")[["price", "freight_value"]].sum()
    pay_type = rng.choice(["credit_card", "boleto", "voucher", "debit_card"], n_orders,
                          p=[0.75, 0.20, 0.03, 0.02])
    installments = np.where(pay_type == "credit_card", rng.choice(range(1, 11), n_orders), 1)
    payments = pd.DataFrame({
        "order_id": order_ids,
        "payment_sequential": 1,
        "payment_type": pay_type,
        "payment_installments": installments,
        "payment_value": (agg.loc[order_ids, "price"] + agg.loc[order_ids, "freight_value"]).round(2).values,
    })

    # ---------- reviews (the TARGET lives here) ----------
    # Late delivery and very long delivery make a bad review much more likely.
    delivery_days = pd.Series(actual_days)
    delay_days = (delivery_days - estimated_days).values
    freight_ratio = (agg.loc[order_ids, "freight_value"] / agg.loc[order_ids, "price"]).values
    logit = (1.6 - 2.8 * (delay_days > 0) - 0.04 * np.clip(delivery_days.values - 20, 0, None)
             - 0.5 * np.clip(freight_ratio - 0.4, 0, 2) + rng.normal(0, 0.8, n_orders))
    p_good = 1 / (1 + np.exp(-logit))
    good = rng.random(n_orders) < p_good
    score = np.where(good, rng.choice([4, 5], n_orders, p=[0.25, 0.75]),
                     rng.choice([1, 2, 3], n_orders, p=[0.55, 0.2, 0.25]))
    has_review = rng.random(n_orders) > 0.02
    reviews = pd.DataFrame({
        "review_id": [uid() for _ in range(n_orders)],
        "order_id": order_ids,
        "review_score": score,
        "review_comment_title": np.nan,
        "review_comment_message": np.nan,
        "review_creation_date": fmt(pd.Series(estimated)),
        "review_answer_timestamp": fmt(pd.Series(estimated + pd.Timedelta(days=1))),
    })[has_review]
    # a few duplicated reviews for the same order (the real data has this too)
    dup = reviews.sample(max(5, n_orders // 100), random_state=seed).copy()
    dup["review_id"] = [uid() for _ in range(len(dup))]
    dup["review_score"] = rng.integers(1, 6, len(dup))
    dup["review_answer_timestamp"] = fmt(pd.Series(estimated[:0]).reindex(dup.index)).fillna("2018-09-01 00:00:00")
    reviews = pd.concat([reviews, dup], ignore_index=True)

    translation = pd.DataFrame({"product_category_name": CATEGORIES,
                                "product_category_name_english": CATEGORY_EN})
    return {
        "olist_customers_dataset.csv": customers,
        "olist_orders_dataset.csv": orders,
        "olist_order_items_dataset.csv": items,
        "olist_order_payments_dataset.csv": payments,
        "olist_order_reviews_dataset.csv": reviews,
        "olist_products_dataset.csv": products,
        "product_category_name_translation.csv": translation,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--n", type=int, default=6000, help="number of orders")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for name, df in make(args.n, args.seed).items():
        df.to_csv(os.path.join(args.out, name), index=False)
        print(f"wrote {name:45s} {len(df):>7,} rows")
    print(f"\nFake sample data ready in: {args.out}")
