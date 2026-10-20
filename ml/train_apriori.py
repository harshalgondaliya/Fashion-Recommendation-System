
from pathlib import Path
import json
import math

import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from mlxtend.frequent_patterns import apriori, association_rules


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "data/processed/hm/transactions_sample.csv"
OUT = ROOT / "ml/artifacts"
REPORTS = ROOT / "data/reports"

TOP_N_ITEMS = 300
MIN_SUPPORT = 0.0005
MIN_CONFIDENCE = 0.05
TOP_K = 5

OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD AND CLEAN TRANSACTIONS
# --------------------------------------------------

print("Loading transaction sample...")

if not SOURCE.exists():
    raise FileNotFoundError(f"Transaction file not found: {SOURCE}")

df = pd.read_csv(
    SOURCE,
    dtype={"customer_id": str, "article_id": str},
    usecols=["t_dat", "customer_id", "article_id"],
)

df["t_dat"] = pd.to_datetime(df["t_dat"], errors="coerce")
df["customer_id"] = df["customer_id"].str.strip()
df["article_id"] = df["article_id"].str.strip()

df = df.dropna(subset=["t_dat", "customer_id", "article_id"])
df = df[
    (df["customer_id"] != "") &
    (df["article_id"] != "")
]
df = df.drop_duplicates(["t_dat", "customer_id", "article_id"])

if df.empty:
    raise ValueError("No valid transactions remain after cleaning.")


# --------------------------------------------------
# 3. CHRONOLOGICAL TRAIN / TEST SPLIT
# --------------------------------------------------

latest_date = df["t_dat"].max()

train_rows = df[df["t_dat"] < latest_date].copy()
test_rows = df[df["t_dat"] == latest_date].copy()

if train_rows.empty or test_rows.empty:
    raise ValueError("Could not create a date-based train/test split.")

training_start = train_rows["t_dat"].min().date()
training_end = train_rows["t_dat"].max().date()
test_date = latest_date.date()

assert train_rows["t_dat"].max() < test_rows["t_dat"].min()

print(f"Training period: {training_start} to {training_end}")
print(f"Test date: {test_date}")


# --------------------------------------------------
# 4. SELECT CANDIDATE PRODUCTS USING TRAINING DATA ONLY
# --------------------------------------------------

top_items = set(
    train_rows["article_id"]
    .value_counts()
    .head(TOP_N_ITEMS)
    .index
)

if len(top_items) < 2:
    raise ValueError("At least two candidate products are required.")


def make_baskets(rows):
    baskets = (
        rows.groupby(["t_dat", "customer_id"])["article_id"]
        .apply(lambda values: sorted(set(values) & top_items))
        .tolist()
    )
    return [basket for basket in baskets if len(basket) >= 2]


train_baskets = make_baskets(train_rows)
test_baskets = make_baskets(test_rows)

print(f"Training baskets: {len(train_baskets):,}")
print(f"Test baskets: {len(test_baskets):,}")
print(f"Candidate products: {len(top_items):,}")

if len(train_baskets) < 2:
    raise ValueError("Too few training baskets to mine association rules.")


# --------------------------------------------------
# 5. BUILD SPARSE TRAINING MATRIX
# --------------------------------------------------

mlb = MultiLabelBinarizer(
    classes=sorted(top_items),
    sparse_output=True,
)

matrix = mlb.fit_transform(train_baskets)

encoded = pd.DataFrame.sparse.from_spmatrix(
    matrix.astype(bool),
    columns=mlb.classes_,
)

# IMPORTANT:
# Only train_baskets are used to mine itemsets and rules.
# test_baskets are reserved for evaluation.


# --------------------------------------------------
# 6. MINE FREQUENT ITEMSETS
# --------------------------------------------------

print("Mining frequent itemsets...")

itemsets = apriori(
    encoded,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=2,
    low_memory=True,
)

if itemsets.empty:
    raise ValueError(
        "No frequent itemsets found. Inspect the data or support threshold."
    )

itemsets_export = itemsets.copy()
itemsets_export["itemsets"] = itemsets_export["itemsets"].apply(
    lambda values: " | ".join(sorted(values))
)

itemsets_export.to_csv(
    OUT / "frequent_itemsets.csv",
    index=False,
)

# Keep the original frozensets for association-rule generation.
pair_count = int(itemsets["itemsets"].map(len).eq(2).sum())

if pair_count == 0:
    raise ValueError(
        "No frequent pairs found. Inspect basket sizes or MIN_SUPPORT."
    )


# --------------------------------------------------
# 7. GENERATE ASSOCIATION RULES
# --------------------------------------------------

print("Generating association rules...")

rules = association_rules(
    itemsets,
    metric="confidence",
    min_threshold=MIN_CONFIDENCE,
)

# Correctly count rules before applying the lift filter.
rules_before_lift_filter = int(len(rules))

rules = rules[rules["lift"] > 1].copy()

if rules.empty:
    raise ValueError(
        "No rules with lift > 1 were found."
    )

rules["antecedents"] = rules["antecedents"].apply(
    lambda values: " | ".join(sorted(values))
)
rules["consequents"] = rules["consequents"].apply(
    lambda values: " | ".join(sorted(values))
)

rules = rules.sort_values(
    ["confidence", "lift", "support"],
    ascending=False,
)

rules.to_csv(
    OUT / "association_rules.csv",
    index=False,
)

print(f"Rules before lift filter: {rules_before_lift_filter:,}")
print(f"Rules retained after lift filter: {len(rules):,}")


# --------------------------------------------------
# 8. BUILD A LOOKUP FOR ONE-TO-ONE RULES
# --------------------------------------------------

lookup = {}

for _, row in rules.iterrows():
    antecedent = row["antecedents"].split(" | ")
    consequent = row["consequents"].split(" | ")

    if len(antecedent) == 1 and len(consequent) == 1:
        lookup.setdefault(antecedent[0], []).append(
            (
                consequent[0],
                float(row["confidence"]),
                float(row["lift"]),
            )
        )

for seed in lookup:
    lookup[seed].sort(
        key=lambda item: (item[1], item[2]),
        reverse=True,
    )


# --------------------------------------------------
# 9. EVALUATE APRIORI ON HELD-OUT TEST BASKETS
# --------------------------------------------------

print("Evaluating held-out test baskets...")

precisions = []
recalls = []
f1_scores = []
hits = []
ndcgs = []
evaluated = 0

for basket in test_baskets:
    seed = basket[0]
    relevant = set(basket[1:])

    recommendations = [
        item
        for item, _, _ in lookup.get(seed, [])
        if item != seed
    ]

    recommendations = list(dict.fromkeys(recommendations))[:TOP_K]

    if not relevant:
        continue

    evaluated += 1

    recommended_set = set(recommendations)
    true_hits = len(recommended_set & relevant)

    precision = true_hits / TOP_K
    recall = true_hits / len(relevant)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    hit = float(true_hits > 0)

    dcg = sum(
        1 / math.log2(rank + 2)
        for rank, item in enumerate(recommendations)
        if item in relevant
    )

    ideal_count = min(len(relevant), TOP_K)
    idcg = sum(
        1 / math.log2(rank + 2)
        for rank in range(ideal_count)
    )

    ndcg = dcg / idcg if idcg > 0 else 0.0

    precisions.append(precision)
    recalls.append(recall)
    f1_scores.append(f1)
    hits.append(hit)
    ndcgs.append(ndcg)


def mean_or_zero(values):
    return sum(values) / len(values) if values else 0.0


# --------------------------------------------------
# 10. SAVE METADATA AND METRICS
# --------------------------------------------------

metrics = {
    "evaluation_method": (
        "customer-date basket proxy; one seed, remaining items as targets"
    ),
    "training_start": str(training_start),
    "training_end": str(training_end),
    "test_date": str(test_date),
    "top_k": TOP_K,
    "candidate_article_count": len(top_items),
    "training_baskets": len(train_baskets),
    "test_baskets": len(test_baskets),
    "evaluated_baskets": evaluated,
    "min_support": MIN_SUPPORT,
    "min_confidence": MIN_CONFIDENCE,
    "frequent_itemsets": int(len(itemsets)),
    "frequent_pairs": pair_count,
    "rules_before_lift_filter": rules_before_lift_filter,
    "rules_saved": int(len(rules)),
    "precision_at_k": mean_or_zero(precisions),
    "recall_at_k": mean_or_zero(recalls),
    "f1_at_k": mean_or_zero(f1_scores),
    "hit_rate_at_k": mean_or_zero(hits),
    "ndcg_at_k": mean_or_zero(ndcgs),
    "limitations": [
        "Only the first 200,000 source rows were sampled.",
        "The sample covers a short early date range.",
        "Customer-date groups are proxies, not confirmed checkout baskets.",
        "Only the 300 most frequent training-period articles were considered.",
        "Metrics are preliminary, not production performance.",
    ],
}

with (OUT / "model_metadata.json").open("w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)

pd.DataFrame([metrics]).to_csv(
    REPORTS / "apriori_metrics.csv",
    index=False,
)


# --------------------------------------------------
# 11. FINISH
# --------------------------------------------------

print("\nAPRIORI TRAINING COMPLETE")
print(f"Frequent itemsets: {OUT / 'frequent_itemsets.csv'}")
print(f"Association rules: {OUT / 'association_rules.csv'}")
print(f"Metadata: {OUT / 'model_metadata.json'}")
print(f"Metrics: {REPORTS / 'apriori_metrics.csv'}")
print(f"Training end: {training_end}")
print(f"Test date: {test_date}")
print(f"Training baskets: {len(train_baskets):,}")
print(f"Test baskets: {len(test_baskets):,}")
print(f"Rules saved: {len(rules):,}")
print(f"Baskets evaluated: {evaluated:,}")

print("\nPreliminary Apriori metrics:")
for key in [
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "hit_rate_at_k",
    "ndcg_at_k",
]:
    print(f"{key}: {metrics[key]:.4f}")
