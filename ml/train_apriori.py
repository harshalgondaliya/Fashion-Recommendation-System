from pathlib import Path
import json
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from mlxtend.frequent_patterns import apriori, association_rules

SOURCE = Path("data/processed/hm/transactions_sample.csv")
OUT = Path("ml/artifacts")
REPORTS = Path("data/reports")
TOP_N_ITEMS = 300
MIN_SUPPORT = 0.0005
TOP_K = 5

OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

print("Loading the bounded transaction sample...")
df = pd.read_csv(
    SOURCE,
    dtype={"customer_id": str, "article_id": str},
    usecols=["t_dat", "customer_id", "article_id"],
)
df["t_dat"] = pd.to_datetime(df["t_dat"], errors="coerce")
df = df.dropna(subset=["t_dat", "customer_id", "article_id"])
df = df.drop_duplicates(["t_dat", "customer_id", "article_id"])

latest_date = df["t_dat"].max()
train_rows = df[df["t_dat"] < latest_date].copy()
test_rows = df[df["t_dat"] == latest_date].copy()

if train_rows.empty or test_rows.empty:
    raise ValueError("Could not create a date-based train/test split.")

print(f"Training dates: {train_rows['t_dat'].min().date()} to {train_rows['t_dat'].max().date()}")
print(f"Test date: {latest_date.date()}")

# Rank articles by frequency in the training period only.
top_items = set(train_rows["article_id"].value_counts().head(TOP_N_ITEMS).index)

def make_baskets(rows):
    baskets = (
        rows.groupby(["t_dat", "customer_id"])["article_id"]
        .apply(lambda x: sorted(set(x) & top_items))
        .tolist()
    )
    return [basket for basket in baskets if len(basket) >= 2]

train_baskets = make_baskets(train_rows)
test_baskets = make_baskets(test_rows)

print(f"Training customer-date baskets (2+ selected items): {len(train_baskets):,}")
print(f"Test customer-date baskets (2+ selected items): {len(test_baskets):,}")
print(f"Candidate articles: {len(top_items):,}")

if len(train_baskets) < 2:
    raise ValueError("Too few training baskets. Increase the transaction sample.")

# Sparse one-hot representation keeps memory use manageable.
mlb = MultiLabelBinarizer(classes=sorted(top_items), sparse_output=True)
matrix = mlb.fit_transform(train_baskets)
encoded = pd.DataFrame.sparse.from_spmatrix(
    matrix.astype(bool), columns=mlb.classes_
)

print("Mining frequent itemsets with Apriori...")
itemsets = apriori(
    encoded,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=2,
    low_memory=True,
)

if itemsets.empty or not itemsets["itemsets"].map(len).eq(2).any():
    raise ValueError(
        "No frequent pairs found at the current support threshold. "
        "We need to inspect basket sizes or adjust MIN_SUPPORT."
    )

itemsets["itemsets"] = itemsets["itemsets"].apply(
    lambda items: " | ".join(sorted(items))
)
itemsets.to_csv(OUT / "frequent_itemsets.csv", index=False)

# Re-create the itemsets as frozensets for association-rule calculation.
itemsets_for_rules = apriori(
    encoded,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=2,
    low_memory=True,
)
rules = association_rules(
    itemsets_for_rules,
    metric="confidence",
    min_threshold=0.05,
)
rules = rules[rules["lift"] > 1].copy()

if rules.empty:
    raise ValueError(
        "No rules with lift > 1 were found. Inspect the frequent pairs "
        "before changing thresholds."
    )

rules["antecedents"] = rules["antecedents"].apply(
    lambda x: " | ".join(sorted(x))
)
rules["consequents"] = rules["consequents"].apply(
    lambda x: " | ".join(sorted(x))
)
rules = rules.sort_values(
    ["confidence", "lift", "support"], ascending=False
)
rules.to_csv(OUT / "association_rules.csv", index=False)

# Build recommendation candidates from the learned one-item -> one-item rules.
lookup = {}
for _, row in rules.iterrows():
    antecedent = row["antecedents"].split(" | ")
    consequent = row["consequents"].split(" | ")
    if len(antecedent) == 1 and len(consequent) == 1:
        lookup.setdefault(antecedent[0], []).append(
            (consequent[0], float(row["confidence"]), float(row["lift"]))
        )

for seed in lookup:
    lookup[seed].sort(key=lambda x: (x[1], x[2]), reverse=True)

# Evaluation: one item is the seed; other items in the held-out basket
# are relevance targets. This is an initial proxy evaluation, not a
# claim that the customer-date group was a confirmed checkout basket.
precisions, recalls, f1s, hits, ndcgs = [], [], [], [], []
evaluated = 0

for basket in test_baskets:
    seed = basket[0]
    relevant = set(basket[1:])
    candidates = [
        item for item, _, _ in lookup.get(seed, [])
        if item != seed
    ]
    # Preserve order while removing duplicates.
    recommendations = list(dict.fromkeys(candidates))[:TOP_K]
    if not relevant:
        continue

    evaluated += 1
    recommended_set = set(recommendations)
    true_hits = len(recommended_set & relevant)
    precision = true_hits / TOP_K
    recall = true_hits / len(relevant)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    hit = float(true_hits > 0)

    dcg = sum(
        1 / __import__("math").log2(rank + 2)
        for rank, item in enumerate(recommendations)
        if item in relevant
    )
    ideal_count = min(len(relevant), TOP_K)
    idcg = sum(
        1 / __import__("math").log2(rank + 2)
        for rank in range(ideal_count)
    )
    ndcg = dcg / idcg if idcg else 0.0

    precisions.append(precision)
    recalls.append(recall)
    f1s.append(f1)
    hits.append(hit)
    ndcgs.append(ndcg)

metrics = {
    "evaluation_method": "customer-date basket proxy; one seed, remaining items as targets",
    "test_date": str(latest_date.date()),
    "top_k": TOP_K,
    "candidate_article_count": len(top_items),
    "training_baskets": len(train_baskets),
    "test_baskets": len(test_baskets),
    "evaluated_baskets": evaluated,
    "min_support": MIN_SUPPORT,
    "rules_before_lift_filter": int(len(itemsets_for_rules)),
    "rules_saved": int(len(rules)),
    "precision_at_k": sum(precisions) / len(precisions) if precisions else 0.0,
    "recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
    "f1_at_k": sum(f1s) / len(f1s) if f1s else 0.0,
    "hit_rate_at_k": sum(hits) / len(hits) if hits else 0.0,
    "ndcg_at_k": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
    "limitations": [
        "Only the first 200,000 source rows were sampled.",
        "The sample covers a short early date range.",
        "Customer-date groups are proxies, not confirmed checkout baskets.",
        "Only the 300 most frequent training-period articles were considered.",
        "Metrics are preliminary and should not be reported as production performance."
    ]
}

with (OUT / "model_metadata.json").open("w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

pd.DataFrame([metrics]).to_csv(REPORTS / "apriori_metrics.csv", index=False)

print("\nAPRIORI TRAINING COMPLETE")
print(f"Frequent itemsets saved: {OUT / 'frequent_itemsets.csv'}")
print(f"Association rules saved: {OUT / 'association_rules.csv'}")
print(f"Metadata saved: {OUT / 'model_metadata.json'}")
print(f"Metrics saved: {REPORTS / 'apriori_metrics.csv'}")
print(f"Rules retained (lift > 1): {len(rules):,}")
print(f"Baskets evaluated: {evaluated:,}")
print("\nPreliminary metrics:")
for key in ["precision_at_k", "recall_at_k", "f1_at_k", "hit_rate_at_k", "ndcg_at_k"]:
    print(f"{key}: {metrics[key]:.4f}")
