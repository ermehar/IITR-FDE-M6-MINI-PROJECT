# A3 - Drift check
# Train my chosen classical model (balanced weights) on the FULL sample,
# then score it on drift_window.csv (Nov-Dec 2025 complaints).
# Compare desk mix, median length and scores with my held-out results.
# Run: python a3_drift_check.py

import os
import pandas as pd

import config
from c2_classical_router import BASE_PARAMS, train_and_log

sample = pd.read_csv(config.SAMPLE_FILE)
drift = pd.read_csv(config.DRIFT_FILE)
print("Drift rows:", len(drift), " dates:", drift["date_received"].min(), "to", drift["date_received"].max())

params = BASE_PARAMS.copy()
params["class_weight"] = "balanced"
os.makedirs("models", exist_ok=True)

model, preds, acc, f1 = train_and_log(params, "a3_drift_window_balanced", sample, drift,
                                      save_model_as="models/final_balanced_full.joblib",
                                      extra_tags={"note": "trained on full 20k sample, scored on drift_window"})

# compare desk mix
mix = pd.DataFrame({
    "sample_share": sample["desk"].value_counts(normalize=True),
    "drift_share": drift["desk"].value_counts(normalize=True),
}).round(3)
mix["change_points"] = ((mix["drift_share"] - mix["sample_share"]) * 100).round(1)
print("\nDesk mix:")
print(mix)

# compare length + mask
summary = pd.DataFrame({
    "sample": [sample["narrative"].str.len().median(), sample["narrative"].str.contains("XXXX").mean()],
    "drift": [drift["narrative"].str.len().median(), drift["narrative"].str.contains("XXXX").mean()],
}, index=["median_length", "share_with_XXXX"]).round(3)
print("\n", summary)

# per desk F1 on drift vs held-out
from sklearn.metrics import f1_score
drift_f1 = f1_score(drift["desk"], preds, labels=config.DESKS, average=None)
held = pd.read_csv(os.path.join(config.RESULTS_DIR, "report_b1_balanced_weights.txt"), sep=r"\s{2,}", engine="python", skiprows=1, nrows=8, header=None, index_col=0)
per_desk = pd.DataFrame({"heldout_f1": held[3].values, "drift_f1": drift_f1.round(2)}, index=config.DESKS)
print("\nPer desk F1:")
print(per_desk)

b1 = pd.read_csv(os.path.join(config.RESULTS_DIR, "b1_tuning_table.csv")).set_index("run")
scores = pd.DataFrame({
    "heldout_test (stratified)": [b1.loc["b1_balanced_weights", "accuracy"], b1.loc["b1_balanced_weights", "macro_f1"]],
    "drift_window": [round(acc, 4), round(f1, 4)],
}, index=["accuracy", "macro_f1"])
print("\n", scores)

with open(os.path.join(config.RESULTS_DIR, "a3_drift_report.txt"), "w") as f:
    f.write("Desk mix\n" + mix.to_string() + "\n\nLength / mask\n" + summary.to_string()
            + "\n\nPer desk F1\n" + per_desk.to_string() + "\n\nScores\n" + scores.to_string() + "\n")
print("\nSaved results/a3_drift_report.txt")
