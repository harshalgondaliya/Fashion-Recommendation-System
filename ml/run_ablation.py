from pathlib import Path
import math
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ARTICLES_PATH = ROOT / "data/processed/hm/articles_clean.csv"
TRANSACTIONS_PATH = ROOT / "data/processed/hm/transactions_sample.csv"
RULES_PATH = ROOT / "ml/artifacts/association_rules.csv"
OUTPUT_PATH = ROOT / "data/reports/recommender_ablation.csv"
SUMMARY_PATH = ROOT / "data/reports/recommender_ablation_summary.json"

TOP_N_ITEMS = 300
K_VALUES = (5, 10)

NEUTRAL_COLORS = {
    "black", "white", "off white", "grey", "gray",
    "beige", "navy", "navy blue", "cream", "brown",
}

COMPLEMENTARY_TYPES = {
    "top": {"bottom", "shoe", "outerwear", "accessory"},
    "bottom": {"top", "shoe", "outerwear", "accessory"},
    "dress": {"shoe", "outerwear", "accessory"},
    "shoe": {"top", "bottom", "dress", "outerwear"},
    "outerwear": {"top", "bottom", "dress", "shoe"},
    "accessory": {"top", "bottom", "dress", "outerwear", "shoe"},
}


def outfit_group(product_type, product_group):
    text = f"{product_type} {product_group}".lower()

    if any(x in text for x in ["dress", "dungaree"]):
        return "dress"
    if any(x in text for x in [
        "shoe", "boot", "sandal", "heel", "slipper"
    ]):
        return "shoe"
    if any(x in text for x in [
        "trouser", "jean", "skirt", "short", "legging",
        "swimwear bottom", "bikini bottom", "bottom"
    ]):
        return "bottom"
    if any(x in text for x in ["coat", "jacket", "blazer", "cardigan"]):
        return "outerwear"
    if any(x in text for x in [
        "bag", "belt", "hat", "scarf", "jewellery", "sock"
    ]):
        return "accessory"
    if any(x in text for x in [
        "top", "shirt", "tee", "blouse", "sweater",
        "hoodie", "vest", "bra"
    ]):
        return "top"

    return "other"


def category_score(seed_group, candidate_group):
    if candidate_group == seed_group:
        return 0.15
    if candidate_group in COMPLEMENTARY_TYPES.get(seed_group, set()):
        return 1.0
    return 0.35


def color_score(seed_color, candidate_color):
    seed_color = str(seed_color).strip().lower()
    candidate_color = str(candidate_color).strip().lower()

    if seed_color == candidate_color:
        return 0.45
    if seed_color in NEUTRAL_COLORS or candidate_color in NEUTRAL_COLORS:
        return 1.0
    return 0.65


def metrics_at_k(recommendations, relevant, k):
    ranked = recommendations[:k]
    hits = sum(item in relevant for item in ranked)

    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    dcg = sum(
        1 / math.log2(rank + 2)
        for rank, item in enumerate(ranked)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / math.log2(rank + 2) for rank in range(ideal_hits))

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hit_rate": float(hits > 0),
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def main():
    for path in [ARTICLES_PATH, TRANSACTIONS_PATH, RULES_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading catalogue, transactions, and training-period rules...")

    articles = pd.read_csv(ARTICLES_PATH, dtype=str).fillna("")
    transactions = pd.read_csv(
        TRANSACTIONS_PATH,
        dtype={"customer_id": str, "article_id": str},
        usecols=["t_dat", "customer_id", "article_id"],
    )
    rules = pd.read_csv(RULES_PATH, dtype=str).fillna("")

    articles["article_id"] = articles["article_id"].str.strip()
    transactions["article_id"] = transactions["article_id"].str.strip()
    transactions["t_dat"] = pd.to_datetime(
        transactions["t_dat"], errors="coerce"
    )
    transactions = transactions.dropna(
        subset=["t_dat", "customer_id", "article_id"]
    )
    transactions = transactions.drop_duplicates(
        ["t_dat", "customer_id", "article_id"]
    )

    latest_date = transactions["t_dat"].max()
    train = transactions[transactions["t_dat"] < latest_date].copy()
    test = transactions[transactions["t_dat"] == latest_date].copy()

    if train.empty or test.empty:
        raise ValueError("Could not create chronological train/test split.")

    catalogue_ids = set(articles["article_id"])
    popularity = train["article_id"].value_counts()
    candidate_ids = [
        item for item in popularity.index[:TOP_N_ITEMS]
        if item in catalogue_ids
    ]
    candidate_set = set(candidate_ids)

    if len(candidate_ids) < 2:
        raise ValueError("Too few candidate products.")

    # Verify the saved rules' recorded training window matches this split.
    metadata_path = ROOT / "ml/artifacts/model_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_end = str(train["t_dat"].max().date())
    expected_test = str(latest_date.date())

    if metadata.get("training_end") != expected_end:
        raise ValueError(
            "Rule metadata training_end does not match evaluation split. "
            "Run python ml/train_apriori.py first."
        )
    if metadata.get("test_date") != expected_test:
        raise ValueError(
            "Rule metadata test_date does not match evaluation split."
        )

    product_info = articles.set_index("article_id").to_dict("index")
    popularity_max = max(
        (int(popularity.get(item, 0)) for item in candidate_ids),
        default=1,
    )

    def popularity_score(item):
        return int(popularity.get(item, 0)) / popularity_max

    # Same confidence * normalized log-lift association score as evaluator.
    association = {}
    for _, rule in rules.iterrows():
        seed_id = rule["antecedents"]
        item_id = rule["consequents"]

        if seed_id == item_id:
            continue
        if seed_id not in candidate_set or item_id not in candidate_set:
            continue

        confidence = float(rule["confidence"])
        lift = float(rule["lift"])
        strength = confidence * min(
            math.log1p(max(lift, 0.0)) / math.log1p(100),
            1.0,
        )
        association[(seed_id, item_id)] = max(
            association.get((seed_id, item_id), 0.0),
            strength,
        )

    def make_baskets(frame):
        baskets = (
            frame.groupby(["t_dat", "customer_id"])["article_id"]
            .apply(lambda values: sorted(set(values) & candidate_set))
            .tolist()
        )
        return [basket for basket in baskets if len(basket) >= 2]

    test_baskets = make_baskets(test)
    if not test_baskets:
        raise ValueError("No eligible test baskets.")

    variants = [
        ("hybrid_full", True, True, True),
        ("hybrid_no_colour", True, False, True),
        ("hybrid_no_category", False, True, True),
        ("hybrid_no_popularity", True, True, False),
    ]

    accumulators = {
        (name, k): {
            metric: []
            for metric in ["precision", "recall", "f1", "hit_rate", "ndcg"]
        }
        for name, _, _, _ in variants
        for k in K_VALUES
    }

    # Identical leave-one-item-out queries for every variant.
    query_count = 0

    for basket in test_baskets:
        for seed_id in basket:
            relevant = set(basket) - {seed_id}
            if not relevant:
                continue

            query_count += 1
            seed_product = product_info.get(seed_id, {})
            seed_group = outfit_group(
                seed_product.get("product_type_name", ""),
                seed_product.get("product_group_name", ""),
            )
            seed_color = seed_product.get("colour_group_name", "")

            candidates = [item for item in candidate_ids if item != seed_id]

            def features(item):
                product = product_info[item]
                return (
                    association.get((seed_id, item), 0.0),
                    category_score(
                        seed_group,
                        outfit_group(
                            product.get("product_type_name", ""),
                            product.get("product_group_name", ""),
                        ),
                    ),
                    color_score(
                        seed_color,
                        product.get("colour_group_name", ""),
                    ),
                    popularity_score(item),
                )

            learned = [
                item for item in candidates
                if association.get((seed_id, item), 0.0) > 0
            ]
            fallback = [
                item for item in candidates
                if association.get((seed_id, item), 0.0) <= 0
            ]

            for name, use_category, use_colour, use_popularity in variants:
                def learned_key(item):
                    assoc, category, colour, popular = features(item)
                    return (
                        -assoc,
                        -category if use_category else 0,
                        -colour if use_colour else 0,
                        -popular if use_popularity else 0,
                        item,
                    )

                def fallback_key(item):
                    _, category, colour, popular = features(item)
                    return (
                        -category if use_category else 0,
                        -colour if use_colour else 0,
                        -popular if use_popularity else 0,
                        item,
                    )

                ranked = sorted(learned, key=learned_key)
                ranked += sorted(fallback, key=fallback_key)

                for k in K_VALUES:
                    result = metrics_at_k(ranked, relevant, k)
                    for metric, value in result.items():
                        accumulators[(name, k)][metric].append(value)

    rows = []
    for name, _, _, _ in variants:
        for k in K_VALUES:
            bucket = accumulators[(name, k)]
            row = {
                "model": name,
                "k": k,
                "queries": query_count,
                "test_baskets": len(test_baskets),
                "candidate_count": len(candidate_ids),
                "train_start": str(train["t_dat"].min().date()),
                "train_end": expected_end,
                "test_date": expected_test,
            }
            for metric, values in bucket.items():
                row[f"{metric}@{k}"] = (
                    sum(values) / len(values) if values else 0.0
                )
            rows.append(row)

    result_df = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)

    summary = {
        "evaluation": "chronological holdout, leave-one-item-out",
        "training_start": str(train["t_dat"].min().date()),
        "training_end": expected_end,
        "test_date": expected_test,
        "test_baskets": len(test_baskets),
        "queries": query_count,
        "candidate_count": len(candidate_ids),
        "rules_used": len(association),
        "variants": [name for name, _, _, _ in variants],
        "note": (
            "Ablation variants keep association candidates first and "
            "fallback candidates second. Heuristic ranking effects are "
            "measured on the same test queries."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nABLATION RESULTS")
    print(result_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nCSV saved: {OUTPUT_PATH}")
    print(f"Summary saved: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
