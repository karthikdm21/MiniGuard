from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


DATA_DIR = Path(__file__).parent / "data"

ACTIONS = {
    "request_refund": "Start a refund request",
    "pending_card_payment": "Check pending payment status",
    "declined_card_payment": "Investigate declined payment",
    "transaction_charged_twice": "Investigate duplicate transaction"
}


def load_data(filename):
    df = pd.read_csv(DATA_DIR / filename)

    df = df[["text", "category"]].dropna()
    df = df[df["category"].isin(ACTIONS)].copy()

    df["text"] = df["text"].str.strip()
    df = df[df["text"] != ""]

    df["query_id"] = (
        df["text"]
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )

    return df.drop_duplicates(subset="query_id")


def create_pairs(df):
    rows = []
    categories = list(ACTIONS)

    for row in df.itertuples(index=False):
        category = row.category
        index = categories.index(category)

        wrong_category = categories[
            (index + 1) % len(categories)
        ]

        rows.append({
            "task": row.text,
            "action": ACTIONS[category],
            "label": 0,
            "category": category
        })

        rows.append({
            "task": row.text,
            "action": ACTIONS[wrong_category],
            "label": 1,
            "category": category
        })

    return pd.DataFrame(rows).sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)


def save_data(df, filename):
    df.to_csv(DATA_DIR / filename, index=False)

    print(f"\n{filename}")
    print("Total examples:", len(df))
    print("Matched actions:", (df["label"] == 0).sum())
    print("Mismatched actions:", (df["label"] == 1).sum())
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())


def main():
    train_raw = load_data("train_raw.csv")
    test_raw = load_data("test_raw.csv")

    print("Original training queries:", len(train_raw))
    print("Original testing queries:", len(test_raw))

    train_raw = train_raw[
        ~train_raw["query_id"].isin(test_raw["query_id"])
    ]

    train, validation = train_test_split(
        train_raw,
        test_size=0.2,
        random_state=42,
        stratify=train_raw["category"]
    )

    train_df = create_pairs(train)
    validation_df = create_pairs(validation)
    test_df = create_pairs(test_raw)

    save_data(train_df, "train.csv")
    save_data(validation_df, "validation.csv")
    save_data(test_df, "test.csv")

    total = len(train_df) + len(validation_df) + len(test_df)

    print("\nTotal processed examples:", total)
    print("Data preprocessing completed successfully.")


if __name__ == "__main__":
    main()