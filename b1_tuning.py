# B1 - More classical experiments. Each run changes ONLY ONE thing
# from the baseline (c2_baseline), so I know what caused the change.
# Winner is chosen by macro-F1.
# Run: python b1_tuning.py

import os
import json
import pandas as pd

import config
from c2_classical_router import BASE_PARAMS, train_and_log

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")
os.makedirs("models", exist_ok=True)

# each experiment = baseline + one change
experiments = {
    "b1_balanced_weights": {"class_weight": "balanced"},
    "b1_unigrams_only": {"ngram_max": 1},
    "b1_C_5_weaker_reg": {"C": 5.0},
    "b1_C_0.3_stronger_reg": {"C": 0.3},
}

results = [{"run": "c2_baseline", "change": "none (baseline)"}]
# read baseline numbers back from the saved report is hard, so I just retrain it here quickly
_, _, acc, f1 = train_and_log(BASE_PARAMS, "c2_baseline_again", train_df, test_df,
                              extra_tags={"note": "same as c2_baseline, rerun for the table"})
results[0].update({"accuracy": round(acc, 4), "macro_f1": round(f1, 4)})

for run_name, change in experiments.items():
    params = BASE_PARAMS.copy()
    params.update(change)
    _, _, acc, f1 = train_and_log(params, run_name, train_df, test_df,
                                  save_model_as=f"models/{run_name}.joblib")
    results.append({"run": run_name, "change": str(change), "accuracy": round(acc, 4), "macro_f1": round(f1, 4)})

table = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
print()
print(table.to_string(index=False))

winner = table.iloc[0]["run"]
print("\nWinner by macro-F1:", winner)
table.to_csv(os.path.join(config.RESULTS_DIR, "b1_tuning_table.csv"), index=False)
with open(os.path.join(config.RESULTS_DIR, "b1_winner.json"), "w") as f:
    json.dump({"winner": winner}, f)
