from pathlib import Path
import pandas as pd

path = Path("data/processed/hm/transactions_sample.csv")
if not path.exists():
    raise FileNotFoundError(f"Missing sample: {path}")

df = pd.read_csv(
    path,
    dtype={"customer_id": "string", "article_id": "string"},
)

required = {"t_dat", "customer_id", "article_id"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing expected columns: {sorted(missing)}")

dates = pd.to_datetime(df["t_dat"], errors="coerce")
print("=" * 55)
print("H&M TRANSACTION SAMPLE INSPECTION")
print("=" * 55)
print("Rows:", f"{len(df):,}")
print("Columns:", df.columns.tolist())
print("Unique customers:", f"{df['customer_id'].nunique():,}")
print("Unique articles purchased:", f"{df['article_id'].nunique():,}")
print("Missing customer IDs:", f"{df['customer_id'].isna().sum():,}")
print("Missing article IDs:", f"{df['article_id'].isna().sum():,}")
print("Date range:", dates.min(), "to", dates.max())
print("Rows with invalid dates:", int(dates.isna().sum()))

valid = df.dropna(subset=["customer_id", "article_id"]).copy()
valid["purchase_date"] = dates.loc[valid.index]

# Customer + date is a proxy basket, not a confirmed checkout basket.
basket_sizes = valid.groupby(
    ["customer_id", "purchase_date"]
)["article_id"].nunique()

print("\nCustomer-date basket proxy:")
print("Number of customer-date groups:", f"{len(basket_sizes):,}")
print("Groups with 2+ distinct articles:", f"{(basket_sizes >= 2).sum():,}")
print("Largest group size:", int(basket_sizes.max()) if len(basket_sizes) else 0)
print("\nSample rows:")
print(df.head(5).to_string(index=False))
