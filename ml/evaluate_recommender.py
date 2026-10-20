
from pathlib import Path
import json
import math

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ARTICLES_PATH = ROOT / "data/processed/hm/articles_clean.csv"
TRANSACTIONS_PATH = ROOT / "data/processed/hm/transactions_sample.csv"
RULES_PATH = ROOT / "ml/artifacts/association_rules.csv"
OUTPUT_PATH = ROOT / "data/reports/recommender_evaluation.csv"
SUMMARY_PATH = ROOT / "data/reports/recommender_evaluation_summary.json"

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
    if any(x in text for x in [
        "coat", "jacket", "blazer", "cardigan"
    ]):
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
    if (
        seed_color in NEUTRAL_COLORS
        or candidate_color in NEUTRAL_COLORS
    ):
        return 1.0
    return 0.65


def ranking_metrics(recommendations, relevant, k):
    recommended = recommendations[:k]
    hits = sum(item in relevant for item in recommended)

    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, item in enumerate(recommended)
        if item in relevant
    )

    ideal_hits = min(len(relevant), k)
    idcg = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(ideal_hits)
    )
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hit_rate": float(hits > 0),
        "ndcg": ndcg,
    }


def main():
    for path in [ARTICLES_PATH, TRANSACTIONS_PATH, RULES_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("Loading catalogue, transactions, and Apriori rules...")

    articles = pd.read_csv(ARTICLES_PATH, dtype=str).fillna("")
    transactions = pd.read_csv(
        TRANSACTIONS_PATH,
        dtype={"customer_id": str, "article_id": str},
        usecols=["t_dat", "customer_id", "article_id"],
    )
    rules = pd.read_csv(RULES_PATH, dtype=str).fillna("")

    articles["article_id"] = articles["article_id"].str.strip()
    transactions["article_id"] = (
        transactions["article_id"].astype(str).str.strip()
    )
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
        raise ValueError("Could not create a chronological train/test split.")

    # Choose the candidate set and calculate popularity from training only.
    catalogue_ids = set(articles["article_id"])
    popularity = train["article_id"].value_counts()

    candidate_ids = [
        item for item in popularity.index[:TOP_N_ITEMS]
        if item in catalogue_ids
    ]
    candidate_set = set(candidate_ids)

    if len(candidate_ids) < 2:
        raise ValueError("Too few candidate products for evaluation.")

    print(
        f"Training period: {train['t_dat'].min().date()} "
        f"to {train['t_dat'].max().date()}"
    )
    print(f"Test date: {latest_date.date()}")
    print(f"Candidate products: {len(candidate_ids)}")

    def make_baskets(frame):
        baskets = (
            frame.groupby(["t_dat", "customer_id"])["article_id"]
            .apply(lambda values: sorted(set(values) & candidate_set))
            .tolist()
        )
        return [basket for basket in baskets if len(basket) >= 2]

    test_baskets = make_baskets(test)

    if not test_baskets:
        raise ValueError("No eligible held-out baskets were found.")

    articles = articles.drop_duplicates("article_id")
    product_info = articles.set_index("article_id").to_dict("index")

    max_count = max(
        (int(popularity.get(item, 0)) for item in candidate_ids),
        default=0,
    )
    max_log_popularity = math.log1p(max_count)

    def popularity_score(item):
        count = int(popularity.get(item, 0))
        if max_log_popularity <= 0:
            return 0.0
        return math.log1p(count) / max_log_popularity

    # Load the saved Apriori rules.
    rules["antecedents"] = rules["antecedents"].str.strip()
    rules["consequents"] = rules["consequents"].str.strip()
    rules["confidence"] = pd.to_numeric(
        rules["confidence"], errors="coerce"
    ).fillna(0.0)
    rules["lift"] = pd.to_numeric(
        rules["lift"], errors="coerce"
    ).fillna(0.0)

    rules = rules[
        rules["antecedents"].isin(candidate_set)
        & rules["consequents"].isin(candidate_set)
    ]

    association = {}

    for _, rule in rules.iterrows():
        seed_id = rule["antecedents"]
        item_id = rule["consequents"]

        if seed_id == item_id:
            continue

        lift_strength = min(
            math.log1p(max(float(rule["lift"]), 0.0))
            / math.log1p(100),
            1.0,
        )
        strength = float(rule["confidence"]) * lift_strength

        pair = (seed_id, item_id)
        association[pair] = max(
            association.get(pair, 0.0), strength
        )

    popularity_ranking = sorted(
        candidate_ids,
        key=lambda item: (-int(popularity.get(item, 0)), item),
    )

    def recommend(seed_id, method):
        candidates = [
            item for item in candidate_ids if item != seed_id
        ]

        if method == "popularity":
            return [
                item for item in popularity_ranking if item != seed_id
            ]

        if method == "apriori":
            learned = [
                item for item in candidates
                if association.get((seed_id, item), 0.0) > 0
            ]
            return sorted(
                learned,
                key=lambda item: (
                    -association[(seed_id, item)],
                    -int(popularity.get(item, 0)),
                    item,
                ),
            )

        if method in ("hybrid", "hybrid_tuned"):
            seed_product = product_info.get(seed_id, {})
            seed_group = outfit_group(
                seed_product.get("product_type_name", ""),
                seed_product.get("product_group_name", ""),
            )
            seed_color = seed_product.get("colour_group_name", "")

            def features(item):
                product = product_info[item]
                assoc = association.get((seed_id, item), 0.0)
                category = category_score(
                    seed_group,
                    outfit_group(
                        product.get("product_type_name", ""),
                        product.get("product_group_name", ""),
                    ),
                )
                color = color_score(
                    seed_color,
                    product.get("colour_group_name", ""),
                )
                popular = popularity_score(item)
                return assoc, category, color, popular

            # Learned candidates always rank before attribute-only fallback.
            learned = [
                item for item in candidates
                if association.get((seed_id, item), 0.0) > 0
            ]
            fallback = [
                item for item in candidates
                if association.get((seed_id, item), 0.0) <= 0
            ]

            if method == "hybrid_tuned":
                max_assoc = max(association.values(), default=1.0) or 1.0
                learned.sort(key=lambda item: (-(features(item)[0] / max_assoc + 0.5 * features(item)[3]), item))
            else:
                learned.sort(key=lambda item: (-features(item)[0], -features(item)[1], -features(item)[2], -features(item)[3], item))
            if method == "hybrid_tuned":
                fallback.sort(key=lambda item: (-0.5 * features(item)[3], item))
            else:
                fallback.sort(key=lambda item: (-features(item)[1], -features(item)[2], -features(item)[3], item))

            return learned + fallback

        raise ValueError(f"Unknown method: {method}")

    methods = ["popularity", "apriori", "hybrid", "hybrid_tuned"]
    accumulators = {
        (method, k): {
            "precision": [],
            "recall": [],
            "f1": [],
            "hit_rate": [],
            "ndcg": [],
            "recommended_items": set(),
        }
        for method in methods
        for k in K_VALUES
    }

    query_count = 0
    print(f"Evaluating {len(test_baskets)} held-out baskets...")

    for basket in test_baskets:
        for seed_id in basket:
            relevant = set(basket) - {seed_id}
            if not relevant:
                continue

            query_count += 1

            for method in methods:
                ranked = recommend(seed_id, method)

                for k in K_VALUES:
                    metrics = ranking_metrics(ranked, relevant, k)
                    bucket = accumulators[(method, k)]

                    for name, value in metrics.items():
                        bucket[name].append(value)

                    bucket["recommended_items"].update(ranked[:k])

    if query_count == 0:
        raise ValueError("No evaluation queries were generated.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for method in methods:
        for k in K_VALUES:
            bucket = accumulators[(method, k)]
            row = {
                "model": method,
                "k": k,
                "queries": query_count,
                "test_baskets": len(test_baskets),
                "candidate_count": len(candidate_ids),
                "train_start": str(train["t_dat"].min().date()),
                "train_end": str(train["t_dat"].max().date()),
                "test_date": str(latest_date.date()),
            }

            for metric in [
                "precision", "recall", "f1", "hit_rate", "ndcg"
            ]:
                row[f"{metric}@{k}"] = (
                    sum(bucket[metric]) / query_count
                )

            row["catalog_coverage"] = (
                len(bucket["recommended_items"]) / len(candidate_ids)
            )
            rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False)

    summary = {
        "evaluation": "chronological holdout, leave-one-item-out",
        "basket_definition": (
            "customer-date groups; proxy baskets, not confirmed orders"
        ),
        "candidate_selection": (
            f"top {TOP_N_ITEMS} by training-period frequency"
        ),
        "training_start": str(train["t_dat"].min().date()),
        "training_end": str(train["t_dat"].max().date()),
        "test_date": str(latest_date.date()),
        "test_baskets": len(test_baskets),
        "queries": query_count,
        "candidate_count": len(candidate_ids),
        "rules_used": len(association),
        "metrics_file": str(OUTPUT_PATH.relative_to(ROOT)),
        "hybrid_strategy": (
            "learned association candidates first; compatible/popular "
            "fallback candidates second"
        ),
        "limitations": [
            "Results apply only to the available transaction sample.",
            "Customer-date groups are proxy baskets, not confirmed orders.",
            "Verify saved rules were trained without the held-out test date.",
            "Category and colour compatibility are manually designed heuristics.",
            "Evaluation does not apply the interactive diversity filter.",
        ],
    }

    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nEvaluation results:")
    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print(f"\nMetrics saved to: {OUTPUT_PATH}")
    print(f"Summary saved to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
