from pathlib import Path
from datetime import datetime
import os
import pandas as pd

# Resolve paths from the project location, not the terminal's working directory.
ROOT = Path(__file__).resolve().parents[1]

# Optional Fashion dataset locations can be configured with environment variables.
# Defaults are portable paths inside the project.
FASHION_RAW = Path(
    os.environ.get("FASHION_DATA_DIR", str(ROOT / "data/raw/fashion"))
).expanduser()
FASHION_OUT = Path(
    os.environ.get(
        "FASHION_CLEAN_OUTPUT",
        str(ROOT / "data/processed/fashion/styles_clean.csv")
    )
).expanduser()

HM_RAW = ROOT / "data/raw/hm"
HM_OUT = ROOT / "data/processed/hm/articles_clean.csv"
TX_OUT = ROOT / "data/processed/hm/transactions_sample.csv"

def find_file(folder, filename):
    direct = folder / filename
    if direct.exists():
        return direct
    matches = list(folder.glob(f"*/{filename}"))
    return matches[0] if matches else None

def clean_catalogue(source, output, id_column, fill_columns):
    print(f"\nReading: {source}")
    if source.name == "styles.csv":
        import csv

        with source.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            header = next(reader)
            rows = []
            malformed_rows = 0

            for line_number, row in enumerate(reader, start=2):
                if len(row) > len(header):
                    row = row[:len(header) - 1] + [
                        ",".join(row[len(header) - 1:])
                    ]
                    malformed_rows += 1

                if len(row) != len(header):
                    raise ValueError(
                        f"Cannot safely repair CSV row {line_number}: "
                        f"expected {len(header)} fields, got {len(row)}"
                    )

                rows.append(row)

        df = pd.DataFrame(rows, columns=header, dtype=str)
        df = df.fillna("")
        print(f"Rows repaired by joining extra product-name fields: {malformed_rows}")
    else:
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    original_rows = len(df)

    if id_column not in df.columns:
        raise ValueError(
            f"Expected ID column '{id_column}' in {source}. "
            f"Found: {df.columns.tolist()}"
        )

    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].str.strip()

    df = df[df[id_column] != ""]
    duplicates = int(df[id_column].duplicated().sum())
    df = df.drop_duplicates(subset=[id_column], keep="first")

    for column in fill_columns:
        if column in df.columns:
            df[column] = df[column].replace("", "Unknown")

    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists():
        print(f"Preserving existing output: {output}")
    else:
        df.to_csv(output, index=False)
        print(f"Saved: {output}")

    print(f"Rows read: {original_rows:,}")
    print(f"Duplicate IDs found: {duplicates:,}")
    print(f"Unique records after cleaning: {len(df):,}")
    print(f"Empty IDs remaining: {(df[id_column] == '').sum():,}")
    print("Columns:", ", ".join(df.columns))
    print("Missing/blank values in important fields:")
    for column in fill_columns:
        if column in df.columns:
            missing = int((df[column] == "").sum())
            print(f"  {column}: {missing:,}")

    return df

print("=" * 60)
print("STAGE 2: RECOMMENDATION DATA PREPARATION")
print("=" * 60)

# A. Fashion Product Images catalogue
styles = find_file(FASHION_RAW, "styles.csv")
fashion_images = None

if styles is None:
    print("\nFASHION CATALOGUE NOT FOUND.")
    print(f"Expected styles.csv under: {FASHION_RAW.resolve()}")
    print("Optional: set FASHION_DATA_DIR to the folder containing styles.csv.")
else:
    fashion_df = clean_catalogue(
        styles,
        FASHION_OUT,
        "id",
        ["articleType", "masterCategory", "subCategory",
         "baseColour", "season", "usage"]
    )

    possible_images = styles.parent / "images"
    if possible_images.is_dir():
        fashion_images = possible_images
    elif (FASHION_RAW / "images").is_dir():
        fashion_images = FASHION_RAW / "images"

    if fashion_images:
        image_files = [
            p for p in fashion_images.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        image_ids = {p.stem for p in image_files}
        fashion_ids = set(fashion_df["id"])
        matched = len(fashion_ids & image_ids)
        print(f"\nImage files found: {len(image_files):,}")
        print(f"Catalogue IDs with matching images: {matched:,}")
        print(f"Catalogue IDs without matching images: {len(fashion_ids - image_ids):,}")
    else:
        print("\nImages folder not found next to styles.csv.")

# B. H&M catalogue: keep its IDs separate from Fashion Product Images
hm_articles = HM_RAW / "articles.csv"
if hm_articles.exists():
    if HM_OUT.exists():
        print(f"\nPreserving existing processed H&M catalogue: {HM_OUT}")
        print("The original and previously cleaned catalogue will not be replaced.")
    else:
        clean_catalogue(
            hm_articles,
            HM_OUT,
            "article_id",
            ["product_type_name", "product_group_name", "colour_group_name",
             "perceived_colour_master_name", "graphical_appearance_name",
             "section_name", "garment_group_name", "detail_desc"]
        )

# C. Optional bounded transaction sample; never load the full file
transactions = HM_RAW / "transactions_train.csv"
if not transactions.exists():
    print("\nH&M transactions_train.csv not found.")
    print("Skipping transaction sampling for now; the model cannot learn")
    print("real purchase associations until transaction data is available.")
elif TX_OUT.exists():
    print(f"\nPreserving existing transaction sample: {TX_OUT}")
else:
    print("\nReading only the first 200,000 H&M transactions...")
    tx = pd.read_csv(transactions, dtype=str, nrows=200_000)
    TX_OUT.parent.mkdir(parents=True, exist_ok=True)
    tx.to_csv(TX_OUT, index=False)
    print(f"Sample rows saved: {len(tx):,}")
    print(f"Saved: {TX_OUT}")
    print("Note: this is a development sample, not a random sample.")

# D. Save a timestamped summary
report_dir = ROOT / "data/reports"
report_dir.mkdir(parents=True, exist_ok=True)
report = report_dir / f"stage2_summary_{datetime.now():%Y%m%d_%H%M%S}.txt"
report.write_text(
    "Stage 2 inspection completed.\n"
    f"Fashion styles.csv found: {styles is not None}\n"
    f"H&M articles.csv found: {hm_articles.exists()}\n"
    f"H&M transactions available: {transactions.exists()}\n"
    "Fashion and H&M product IDs were kept separate.\n",
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("STAGE 2 INSPECTION FINISHED")
print(f"Summary: {report}")
print("=" * 60)
