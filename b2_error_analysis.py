# B2 - Error analysis + grouped re-split
# Part 1: find 3 desk pairs that get confused most, print 5 misrouted complaints from each
# Part 2: re-split so complaints with same first 60 chars stay on same side, retrain, compare
# Run: python b2_error_analysis.py

import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
from c2_classical_router import BASE_PARAMS, train_and_log

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# ---------------- Part 1: confused pairs ----------------
winner = json.load(open(os.path.join(config.RESULTS_DIR, "b1_winner.json")))["winner"]
model = joblib.load(f"models/{winner}.joblib")
test_df["predicted"] = model.predict(test_df["narrative"])

wrong = test_df[test_df["desk"] != test_df["predicted"]]
print(f"Model: {winner}. Wrong on {len(wrong)} of {len(test_df)} test complaints\n")

# count pairs in both directions together, e.g. (Cards, Bank) and (Bank, Cards) are same pair
pair_counts = {}
for _, row in wrong.iterrows():
    pair = tuple(sorted([row["desk"], row["predicted"]]))
    pair_counts[pair] = pair_counts.get(pair, 0) + 1

top_pairs = sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)[:3]

lines = []
for (a, b), n in top_pairs:
    lines.append(f"\n================ PAIR: {a} <-> {b}  ({n} misroutes) ================")
    pair_rows = wrong[((wrong["desk"] == a) & (wrong["predicted"] == b)) |
                      ((wrong["desk"] == b) & (wrong["predicted"] == a))]
    sample = pair_rows.sample(n=min(5, len(pair_rows)), random_state=config.SEED)
    for _, row in sample.iterrows():
        lines.append(f"\n[id {row['complaint_id']}] TRUE: {row['desk']} | PREDICTED: {row['predicted']} | product: {row['product']}")
        lines.append(row["narrative"][:700])

text = "\n".join(lines)
print(text)
with open(os.path.join(config.RESULTS_DIR, "b2_misrouted_examples.txt"), "w") as f:
    f.write(text)

# ---------------- Part 2: grouped re-split ----------------
# put train+test back together and split again, but now by group = first 60 characters
full = pd.read_csv(config.SAMPLE_FILE)
groups = full["narrative"].str[:60]

# StratifiedGroupKFold with 5 folds -> one fold is about 20% = my test set
# it keeps each group on one side, and tries to keep desk mix the same
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
train_idx, test_idx = next(sgkf.split(full, full["desk"], groups))
g_train = full.iloc[train_idx]
g_test = full.iloc[test_idx]

overlap = g_test["narrative"].str[:60].isin(set(g_train["narrative"].str[:60])).sum()
print(f"\nGrouped split: train={len(g_train)} test={len(g_test)}, test openings also in train = {overlap}")

balanced = BASE_PARAMS.copy()
balanced["class_weight"] = "balanced"

rows = []
for name, params in [("baseline", BASE_PARAMS), ("balanced", balanced)]:
    _, _, acc_g, f1_g = train_and_log(params, f"b2_grouped_split_{name}", g_train, g_test,
                                      extra_tags={"split": "grouped by first 60 chars"})
    rows.append({"model": name, "split": "grouped", "accuracy": round(acc_g, 4), "macro_f1": round(f1_g, 4)})

# numbers from the normal stratified split (from B1 table)
b1 = pd.read_csv(os.path.join(config.RESULTS_DIR, "b1_tuning_table.csv")).set_index("run")
rows.append({"model": "baseline", "split": "stratified", "accuracy": b1.loc["c2_baseline", "accuracy"], "macro_f1": b1.loc["c2_baseline", "macro_f1"]})
rows.append({"model": "balanced", "split": "stratified", "accuracy": b1.loc["b1_balanced_weights", "accuracy"], "macro_f1": b1.loc["b1_balanced_weights", "macro_f1"]})

table = pd.DataFrame(rows).sort_values(["model", "split"])
print()
print(table.to_string(index=False))
table.to_csv(os.path.join(config.RESULTS_DIR, "b2_resplit_table.csv"), index=False)
