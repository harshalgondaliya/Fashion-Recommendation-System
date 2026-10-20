from pathlib import Path
import itertools
import math
import json

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

ROOT = Path(__file__).resolve().parents[1]
ARTICLES_PATH = ROOT / "data/processed/hm/articles_clean.csv"
TRANSACTIONS_PATH = ROOT / "data/processed/hm/transactions_sample.csv"
OUTPUT_PATH = ROOT / "data/reports/hybrid_weight_tuning.csv"
SUMMARY_PATH = ROOT / "data/reports/hybrid_weight_tuning_summary.json"

TOP_N = 300
MIN_SUPPORT = 0.0005
MIN_CONFIDENCE = 0.05
NEUTRALS = {
    "black", "white", "off white", "grey", "gray",
    "beige", "navy", "navy blue", "cream", "brown"
}
COMPATIBLE = {
    "top": {"bottom", "shoe", "outerwear", "accessory"},
    "bottom": {"top", "shoe", "outerwear", "accessory"},
    "dress": {"shoe", "outerwear", "accessory"},
    "shoe": {"top", "bottom", "dress", "outerwear"},
    "outerwear": {"top", "bottom", "dress", "shoe"},
    "accessory": {"top", "bottom", "dress", "shoe"},
}

def outfit_group(type_name, group_name):
    text = f"{type_name} {group_name}".lower()
    if any(x in text for x in ["dress", "saree", "gown", "jumpsuit"]):
        return "dress"
    if any(x in text for x in ["shoe", "boot", "sandal", "sneaker", "heel"]):
        return "shoe"
    if any(x in text for x in ["trouser", "jean", "skirt", "short", "legging"]):
        return "bottom"
    if any(x in text for x in ["coat", "jacket", "blazer", "cardigan"]):
        return "outerwear"
    if any(x in text for x in ["bag", "belt", "scarf", "hat", "jewellery", "accessory"]):
        return "accessory"
    if any(x in text for x in ["shirt", "top", "blouse", "t-shirt", "sweater"]):
        return "top"
    return "other"

def category_score(seed_group, candidate_group):
    if candidate_group == seed_group:
        return 0.15
    if candidate_group in COMPATIBLE.get(seed_group, set()):
        return 1.0
    return 0.35

def color_score(seed_color, candidate_color):
    a = str(seed_color).strip().lower()
    b = str(candidate_color).strip().lower()
    if a == b:
        return 0.45
    if a in NEUTRALS or b in NEUTRALS:
        return 1.0
    return 0.65

def metrics(ranked, relevant, k):
    hits = sum(item in relevant for item in ranked[:k])
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    dcg = sum(
        1 / math.log2(i + 2)
        for i, item in enumerate(ranked[:k]) if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal_hits))
    ndcg = dcg / idcg if idcg else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hit_rate": float(hits > 0),
        "ndcg": ndcg,
    }

def make_baskets(frame, candidates):
    grouped = frame.groupby(["t_dat", "customer_id"])["article_id"]
    baskets = [sorted(set(group.tolist()) & candidates) for _, group in grouped]
    return [b for b in baskets if len(b) >= 2]

def main():
    for path in [ARTICLES_PATH, TRANSACTIONS_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    print("Loading data...")
    articles = pd.read_csv(ARTICLES_PATH, dtype=str).fillna("")
    transactions = pd.read_csv(
        TRANSACTIONS_PATH,
        dtype={"customer_id": str, "article_id": str},
        usecols=["t_dat", "customer_id", "article_id"],
    )
    transactions["t_dat"] = pd.to_datetime(transactions["t_dat"])
    articles = articles.drop_duplicates("article_id").set_index("article_id")
    catalogue_ids = set(articles.index)

    dates = sorted(transactions["t_dat"].dropna().unique())
    if len(dates) < 3:
        raise ValueError("Need at least three transaction dates for train/validation/test.")

    final_test_date = pd.Timestamp(dates[-1])
    validation_date = pd.Timestamp(dates[-2])
    train = transactions[transactions["t_dat"] < validation_date].copy()
    validation = transactions[transactions["t_dat"] == validation_date].copy()

    if train.empty or validation.empty:
        raise ValueError("Training or validation split is empty.")

    popularity = train["article_id"].value_counts()
    candidate_ids = [
        item for item in popularity.index[:TOP_N] if item in catalogue_ids
    ]
    candidates = set(candidate_ids)
    max_pop = max((int(popularity.get(x, 0)) for x in candidate_ids), default=0)
    max_log_pop = math.log1p(max_pop)

    def pop_score(item):
        return math.log1p(int(popularity.get(item, 0))) / max_log_pop if max_log_pop else 0.0

    print(f"Training: {train['t_dat'].min().date()} to {train['t_dat'].max().date()}")
    print(f"Validation date: {validation_date.date()}")
    print(f"Final test date reserved: {final_test_date.date()}")
    print(f"Candidate products: {len(candidate_ids)}")

    # Build Apriori rules using training data only.
    train_baskets = make_baskets(train, candidates)
    if not train_baskets:
        raise ValueError("No eligible training baskets.")

    basket_df = pd.DataFrame([
        {item: True for item in basket} for basket in train_baskets
    ]).fillna(False).astype(bool)

    itemsets = apriori(
        basket_df,
        min_support=MIN_SUPPORT,
        use_colnames=True,
        max_len=2,
    )
    if itemsets.empty:
        raise ValueError("No frequent itemsets found. Consider lowering MIN_SUPPORT.")

    rules = association_rules(itemsets, metric="confidence", min_threshold=MIN_CONFIDENCE)
    association = {}
    if not rules.empty:
        for _, rule in rules.iterrows():
            left, right = list(rule["antecedents"]), list(rule["consequents"])
            if len(left) != 1 or len(right) != 1:
                continue
            seed, item = left[0], right[0]
            if seed not in candidates or item not in candidates or seed == item:
                continue
            lift_strength = min(
                math.log1p(max(float(rule["lift"]), 0.0)) / math.log1p(100), 1.0
            )
            strength = float(rule["confidence"]) * lift_strength
            association[(seed, item)] = max(association.get((seed, item), 0.0), strength)

    max_assoc = max(association.values(), default=1.0) or 1.0
    validation_baskets = make_baskets(validation, candidates)
    if not validation_baskets:
        raise ValueError("No eligible validation baskets.")

    product_info = articles.to_dict("index")
    group_cache = {item: outfit_group(info.get("product_type_name", ""), info.get("product_group_name", "")) for item, info in product_info.items()}
    queries = []
    for basket in validation_baskets:
        for seed in basket:
            relevant = set(basket) - {seed}
            if relevant:
                queries.append((seed, relevant))

    print(f"Validation baskets: {len(validation_baskets)}; queries: {len(queries)}")
    print(f"Rules learned from training: {len(association)}")
    if not queries:
        raise ValueError("No validation queries generated.")

    # Weight search. Association strength is retained; other features are tuned.
    configs = list(itertools.product(
        [0.0, 0.5, 1.0],       # category
        [0.0, 0.5],            # colour
        [0.5, 1.0],            # popularity
    ))
    rows = []

    for cat_w, color_w, pop_w in configs:
        totals = {
            k: {m: [] for m in ["precision", "recall", "f1", "hit_rate", "ndcg"]}
            for k in [5, 10]
        }

        for seed, relevant in queries:
            seed_product = product_info.get(seed, {})
            seed_group = outfit_group(
                seed_product.get("product_type_name", ""),
                seed_product.get("product_group_name", ""),
            )
            seed_color = seed_product.get("colour_group_name", "")
            learned, fallback = [], []

            for item in candidate_ids:
                if item == seed:
                    continue
                product = product_info[item]
                assoc = association.get((seed, item), 0.0) / max_assoc
                cat = category_score(
                    seed_group,
                    outfit_group(
                        product.get("product_type_name", ""),
                        product.get("product_group_name", ""),
                    ),
                )
                col = color_score(seed_color, product.get("colour_group_name", ""))
                pop = pop_score(item)

                score = assoc + cat_w * cat + color_w * col + pop_w * pop
                if assoc > 0:
                    learned.append((item, score))
                else:
                    fallback.append((item, score))

            # Preserve the current strategy: learned candidates before fallback.
            learned.sort(key=lambda x: (-x[1], x[0]))
            fallback.sort(key=lambda x: (-x[1], x[0]))
            ranked = [x[0] for x in learned + fallback]

            for k in [5, 10]:
                result = metrics(ranked, relevant, k)
                for name, value in result.items():
                    totals[k][name].append(value)

        for k in [5, 10]:
            row = {
                "category_weight": cat_w,
                "colour_weight": color_w,
                "popularity_weight": pop_w,
                "k": k,
                "validation_date": str(validation_date.date()),
                "reserved_test_date": str(final_test_date.date()),
                "validation_baskets": len(validation_baskets),
                "queries": len(queries),
                "candidate_count": len(candidate_ids),
                "rules_count": len(association),
            }
            for name, values in totals[k].items():
                row[f"{name}@{k}"] = sum(values) / len(values)
            rows.append(row)

    results = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    # Choose configuration by validation NDCG@10, then Hit Rate@10.
    at10 = results[results["k"] == 10].sort_values(
        ["ndcg@10", "hit_rate@10", "recall@10"],
        ascending=False,
    )
    best = at10.iloc[0].to_dict()
    summary = {
        "validation_date": str(validation_date.date()),
        "reserved_final_test_date": str(final_test_date.date()),
        "selection_metric": "NDCG@10, tie-break Hit Rate@10 then Recall@10",
        "best_validation_configuration": best,
        "warning": "Validation results are for tuning only. Evaluate the chosen weights once on the reserved final test date.",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\nTOP CONFIGURATIONS BY VALIDATION NDCG@10")
    print(at10.head(10)[[
        "category_weight", "colour_weight", "popularity_weight",
        "precision@10", "recall@10", "hit_rate@10", "ndcg@10"
    ]].to_string(index=False))
    print(f"\nCSV saved: {OUTPUT_PATH}")
    print(f"Summary saved: {SUMMARY_PATH}")
    print("\nBest validation weights:")
    print(f"category={best['category_weight']}, colour={best['colour_weight']}, popularity={best['popularity_weight']}")

if __name__ == "__main__":
    main()
