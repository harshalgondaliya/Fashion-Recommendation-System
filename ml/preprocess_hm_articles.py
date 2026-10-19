from pathlib import Path
import pandas as pd

INPUT = Path("data/raw/hm/articles.csv")
OUTPUT = Path("data/processed/hm/articles_clean.csv")

if not INPUT.exists():
    raise FileNotFoundError(
        f"Cannot find {INPUT}. Check that articles.csv is in data/raw/hm/"
    )

df = pd.read_csv(INPUT, dtype={"article_id": "string"})
original_rows = len(df)

print("Original rows:", original_rows)
print("Original columns:", len(df.columns))
print("Duplicate article IDs:", df["article_id"].duplicated().sum())
print("\nMissing values before cleaning:")
print(df.isna().sum().sort_values(ascending=False).head(10))

# Remove accidental whitespace from text fields.
for column in df.select_dtypes(include=["object", "string"]).columns:
    df[column] = df[column].str.strip()

# Remove rows without a product identifier and remove duplicate IDs.
df = df.dropna(subset=["article_id"])
df = df.drop_duplicates(subset=["article_id"], keep="first")

# Keep missing descriptions empty; label missing category/colour fields.
for column in [
    "product_type_name",
    "product_group_name",
    "colour_group_name",
    "perceived_colour_master_name",
    "graphical_appearance_name",
    "section_name",
    "garment_group_name",
]:
    if column in df.columns:
        df[column] = df[column].fillna("Unknown")

if "detail_desc" in df.columns:
    df["detail_desc"] = df["detail_desc"].fillna("")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nCleaning complete.")
print("Rows before:", original_rows)
print("Rows after:", len(df))
print("Rows removed:", original_rows - len(df))
print("Unique article IDs:", df["article_id"].nunique())
print("Processed file:", OUTPUT)
print("\nSample cleaned products:")
print(
    df[["article_id", "prod_name", "product_type_name",
        "colour_group_name"]].head().to_string(index=False)
)
