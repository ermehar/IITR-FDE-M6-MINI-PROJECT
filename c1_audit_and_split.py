# C1 - Audit the data and split it 80/20
# Run: python c1_audit_and_split.py

import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

import config

os.makedirs(config.RESULTS_DIR, exist_ok=True)

df = pd.read_csv(config.SAMPLE_FILE)
print("Total rows:", len(df))
print("Columns:", list(df.columns))
print("Missing narratives:", df["narrative"].isna().sum())
print()

# ---- 1. share of complaints in each desk ----
desk_share = df["desk"].value_counts(normalize=True).round(4)
print("Share of complaints per desk:")
print(desk_share)
print()

# ---- 2. accuracy if I always predict the biggest desk ----
biggest_desk = desk_share.index[0]
majority_acc = (df["desk"] == biggest_desk).mean()
print(f"Always predicting '{biggest_desk}' gives accuracy = {majority_acc:.3f}")
print()

# ---- 3. narrative length (in characters) ----
lengths = df["narrative"].str.len()
median_len = lengths.median()
p99_len = lengths.quantile(0.99)
print("Median length:", median_len)
print("99th percentile length:", p99_len)
print("Max length:", lengths.max())
print()

# ---- 4. share with the mask token XXXX ----
has_xxxx = df["narrative"].str.contains("XXXX")
xxxx_share = has_xxxx.mean()
print(f"Share of narratives with XXXX: {xxxx_share:.3f}")
print()

# ---- 5. narratives which share same first 60 chars with another one ----
df["first60"] = df["narrative"].str[:60]
counts = df["first60"].value_counts()
# a narrative is "repeated" if its first 60 chars appear more than once
repeated_mask = df["first60"].map(counts) > 1
n_repeated = repeated_mask.sum()
n_groups = (counts > 1).sum()
print("Narratives sharing first 60 chars with another one:", n_repeated)
print("Number of such groups:", n_groups)
print("Top 5 repeated openings:")
print(counts.head(5))
print()

# ---- split 80/20 stratified by desk with fixed seed ----
train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df["desk"], random_state=config.SEED
)
train_df = train_df.drop(columns=["first60"])
test_df = test_df.drop(columns=["first60"])
train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)
print("Train size:", len(train_df), " Test size:", len(test_df))

# how many test complaints have their first 60 chars also in train? (leak check for B2)
train_openings = set(train_df["narrative"].str[:60])
test_in_train = test_df["narrative"].str[:60].isin(train_openings).sum()
print("Test complaints whose first 60 chars also appear in train:", test_in_train)

# ---- save audit table ----
audit = {
    "total_rows": int(len(df)),
    "desk_share": desk_share.to_dict(),
    "biggest_desk": biggest_desk,
    "majority_desk_accuracy": round(float(majority_acc), 4),
    "median_length_chars": float(median_len),
    "p99_length_chars": float(p99_len),
    "share_with_XXXX": round(float(xxxx_share), 4),
    "narratives_sharing_first60": int(n_repeated),
    "groups_sharing_first60": int(n_groups),
    "split": "80/20 stratified by desk, random_state=42",
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
    "test_rows_with_first60_seen_in_train": int(test_in_train),
}
with open(os.path.join(config.RESULTS_DIR, "c1_audit.json"), "w") as f:
    json.dump(audit, f, indent=2)
print("\nSaved results/c1_audit.json")
