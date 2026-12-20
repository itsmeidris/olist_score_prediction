# Data folder

Put the **real Olist CSV files** here (or in your Google Drive folder `olist` if you use Colab):

- olist_orders_dataset.csv
- olist_order_reviews_dataset.csv
- olist_order_items_dataset.csv
- olist_order_payments_dataset.csv
- olist_products_dataset.csv
- olist_customers_dataset.csv
- (olist_geolocation_dataset.csv, olist_sellers_dataset.csv and product_category_name_translation.csv are not needed)

Download: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

## Quick test without the real data

```bash
python scripts/make_sample_data.py          # creates data/sample/ with FAKE data
```

Then run the notebook with `OLIST_DATA_DIR=../data/sample` (see the main README).
The fake data is only for testing that the code works. Never present its results.
