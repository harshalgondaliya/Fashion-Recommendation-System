
from pathlib import Path
import argparse
import math

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ARTICLES_PATH = ROOT / "data/processed/hm/articles_clean.csv"
RULES_PATH = ROOT / "ml/artifacts/association_rules.csv"
TRANSACTIONS_PATH = ROOT / "data/processed/hm/transactions_sample.csv"

NEUTRAL_COLORS = {
    "black", "white", "off white", "grey", "gray",
    "beige", "navy", "navy blue", "cream", "brown",
}

COMPLEMENTARY_TYPES = {
    "swimwear": {"swimwear", "shoe", "outerwear", "accessory"},
    "top": {"bottom", "shoe", "outerwear", "accessory"},
    "bottom": {"top", "shoe", "outerwear", "accessory"},
    "dress": {"shoe", "outerwear", "accessory"},
    "shoe": {"top", "bottom", "dress", "outerwear"},
    "outerwear": {"top", "bottom", "dress", "shoe"},
    "accessory": {"top", "bottom", "dress", "outerwear", "shoe"},
}


def outfit_group(product_type, product_group):
    product_type_lower = str(product_type).strip().lower()
    product_group_lower = str(product_group).strip().lower()
    text = f"{product_type_lower} {product_group_lower}"

    if product_group_lower == "swimwear" or any(
        x in product_type_lower
        for x in ["swimwear", "bikini", "swimsuit"]
    ):
        return "swimwear"

    if any(x in text for x in ["dress", "dungaree"]):
        return "dress"
    if any(x in text for x in [
        "shoe", "boot", "sandal", "heel", "slipper"
    ]):
        return "shoe"
    if any(x in text for x in [
        "trouser", "jean", "skirt", "short", "legging", "bottom", "swimwear"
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


def product_family(name):
    """Normalize simple product-name variants for diversity."""
    return (
        str(name)
        .lower()
        .replace("&", "and")
        .strip()
    )


def select_diverse_recommendations(results, top_k):
    """Keep high-scoring results while limiting repeated product families."""
    if results.empty:
        return results

    results = results.sort_values(
        ["outfit_score", "association_score"],
        ascending=False,
    ).copy()

    results["product_family"] = (
        results["product"]
        .fillna("")
        .str.lower()
        .str.replace(r"\s*\(\d+\)", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    selected = []
    seen_families = set()
    type_counts = {}

    for _, row in results.iterrows():
        family = row["product_family"]
        product_type = row["product_type"]

        if not family or family in seen_families:
            continue

        if type_counts.get(product_type, 0) >= 3:
            continue

        selected.append(row)
        seen_families.add(family)
        type_counts[product_type] = type_counts.get(product_type, 0) + 1

        if len(selected) >= top_k:
            break

    output = pd.DataFrame(selected)

    if not output.empty:
        output = output.drop(columns=["product_family"])

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Recommend compatible H&M products from an article ID."
    )
    parser.add_argument(
        "--article-id",
        required=True,
        help="H&M article ID",
    )
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    for path in [
        ARTICLES_PATH,
        RULES_PATH,
        TRANSACTIONS_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    articles = pd.read_csv(ARTICLES_PATH, dtype=str).fillna("")
    rules = pd.read_csv(RULES_PATH, dtype=str).fillna("")
    transactions = pd.read_csv(
        TRANSACTIONS_PATH,
        dtype={"article_id": str},
    )

    articles["article_id"] = articles["article_id"].str.strip()
    transactions["article_id"] = (
        transactions["article_id"].astype(str).str.strip()
    )

    seed_id = args.article_id.strip()
    seed_rows = articles[articles["article_id"] == seed_id]

    if seed_rows.empty:
        parser.error(
            f"Article ID {seed_id!r} was not found in the H&M catalogue."
        )

    seed = seed_rows.iloc[0]
    seed_group = outfit_group(
        seed["product_type_name"],
        seed["product_group_name"],
    )
    seed_color = seed["colour_group_name"].strip().lower()

    rules["antecedents"] = rules["antecedents"].str.strip()
    rules["consequents"] = rules["consequents"].str.strip()

    matching = rules[rules["antecedents"] == seed_id].copy()
    matching["confidence"] = pd.to_numeric(
        matching["confidence"], errors="coerce"
    ).fillna(0)
    matching["lift"] = pd.to_numeric(
        matching["lift"], errors="coerce"
    ).fillna(0)

    # Popularity estimated from the available transaction sample.
    popularity = transactions["article_id"].value_counts()
    max_popularity = math.log1p(
        float(popularity.max()) if not popularity.empty else 0
    )

    def popularity_score(article_id):
        count = int(popularity.get(article_id, 0))
        if max_popularity <= 0:
            return 0.0
        return math.log1p(count) / max_popularity

    # Association score from the learned Apriori rules.
    association_scores = {}

    for _, rule in matching.iterrows():
        candidate = rule["consequents"]

        if not candidate or candidate == seed_id:
            continue

        lift_score = min(
            math.log1p(max(rule["lift"], 0)) / math.log1p(100),
            1.0,
        )
        strength = rule["confidence"] * lift_score

        association_scores[candidate] = max(
            association_scores.get(candidate, 0.0),
            strength,
        )

    # Start with learned candidates. Add category-compatible fallback
    # candidates only when there are too few learned candidates.
    candidate_ids = set(association_scores)
    article_lookup = articles.drop_duplicates(
        "article_id"
    ).set_index("article_id", drop=False)

    if len(candidate_ids) < args.top_k:
        for article_id in popularity.index:
            if article_id == seed_id or article_id not in article_lookup.index:
                continue

            product = article_lookup.loc[article_id]
            group = outfit_group(
                product["product_type_name"],
                product["product_group_name"],
            )

            if seed_group == "swimwear":
                if group == "swimwear":
                    candidate_ids.add(article_id)
            elif group in COMPLEMENTARY_TYPES.get(seed_group, set()):
                candidate_ids.add(article_id)

            if len(candidate_ids) >= max(args.top_k * 10, 100):
                break

    rows = []

    for article_id in candidate_ids:
        if article_id not in article_lookup.index:
            continue

        product = article_lookup.loc[article_id]
        group = outfit_group(
            product["product_type_name"],
            product["product_group_name"],
        )

        if group == "other":
            continue

        if seed_group == "swimwear" and group == "swimwear":
            category_score = 1.0
        elif group == seed_group:
            category_score = 0.15
        elif group in COMPLEMENTARY_TYPES.get(seed_group, set()):
            category_score = 1.0
        else:
            category_score = 0.35

        candidate_color = product["colour_group_name"].strip().lower()

        if candidate_color == seed_color:
            color_score = 0.45
        elif (
            candidate_color in NEUTRAL_COLORS
            or seed_color in NEUTRAL_COLORS
        ):
            color_score = 1.0
        else:
            color_score = 0.65

        association_score = association_scores.get(article_id, 0.0)
        popularity_value = popularity_score(article_id)

        score = (
            0.55 * association_score
            + 0.20 * category_score
            + 0.15 * color_score
            + 0.10 * popularity_value
        )

        reasons = []

        if association_score > 0:
            reasons.append("learned co-purchase association")
        if category_score >= 0.9:
            reasons.append("complementary outfit category")
        if color_score >= 0.9:
            reasons.append("neutral/versatile colour pairing")
        if popularity_value > 0:
            reasons.append("observed in transaction sample")

        rows.append({
            "article_id": article_id,
            "product": product["prod_name"],
            "product_type": product["product_type_name"],
            "colour": product["colour_group_name"],
            "association_score": round(association_score, 4),
            "outfit_score": round(score, 4),
            "reasons": "; ".join(reasons) or "attribute-based candidate",
        })

    results = pd.DataFrame(rows)

    if results.empty:
        print("No recommendations found for this article.")
        return

    # Apply diversity after ranking.
    results = select_diverse_recommendations(results, args.top_k)

    print("\nSelected product:")
    print(f"  ID: {seed_id}")
    print(f"  Name: {seed['prod_name']}")
    print(f"  Type: {seed['product_type_name']}")
    print(f"  Colour: {seed['colour_group_name']}")

    print(f"\nTop {len(results)} recommendations:\n")
    print(results.to_string(index=False))

    if len(results) < args.top_k:
        print(
            "\nNote: Fewer results were available after applying "
            "the diversity rules."
        )


if __name__ == "__main__":
    main()
