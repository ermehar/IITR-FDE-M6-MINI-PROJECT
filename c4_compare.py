# C4 - Score classical router on the same eval-40 and build the comparison table
# No LLM calls here. Run: python c4_compare.py

import os
import json
import joblib
import pandas as pd
import mlflow
from sklearn.metrics import accuracy_score, f1_score, recall_score

import config

eval40 = pd.read_csv(config.EVAL40_FILE)
llm = pd.read_csv(os.path.join(config.RESULTS_DIR, "c3_llm_answers.csv"))
b1 = pd.read_csv(os.path.join(config.RESULTS_DIR, "b1_tuning_table.csv")).set_index("run")
audit = json.load(open(os.path.join(config.RESULTS_DIR, "c1_audit.json")))
real_mix = pd.Series(audit["desk_share"])  # Halden's real desk mix


def real_mix_misroutes(y_true, y_pred):
    """eval-40 has 5 per desk, but real traffic is 60% Credit reporting.
    So I also estimate misroutes per 1000 at the REAL desk mix:
    sum over desks of (share of desk) x (share of that desk routed wrong) x 1000"""
    recalls = recall_score(y_true, y_pred, labels=config.DESKS, average=None, zero_division=0)
    return sum(real_mix[d] * (1 - r) for d, r in zip(config.DESKS, recalls)) * 1000


mlflow.set_tracking_uri(config.MLFLOW_URI)
mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

rows = []
classical_preds = {}

# baseline row: a "router" that always says the biggest desk (Credit reporting)
test_df = pd.read_csv("data/test.csv")
always = ["Credit reporting"] * len(eval40)
rows.append({
    "router": "Always 'Credit reporting'",
    "heldout_accuracy": round((test_df["desk"] == "Credit reporting").mean(), 4),
    "heldout_macro_f1": round(f1_score(test_df["desk"], ["Credit reporting"] * len(test_df), labels=config.DESKS, average="macro", zero_division=0), 4),
    "heldout_misroutes_per_1000": round((1 - (test_df["desk"] == "Credit reporting").mean()) * 1000),
    "eval40_accuracy": round(accuracy_score(eval40["desk"], always), 3),
    "eval40_macro_f1": round(f1_score(eval40["desk"], always, labels=config.DESKS, average="macro", zero_division=0), 3),
    "eval40_misroutes_per_1000": round((1 - accuracy_score(eval40["desk"], always)) * 1000),
    "est_misroutes_per_1000_real_mix": round(real_mix_misroutes(eval40["desk"], always)),
})
for run_name, label in [("c2_baseline", "Classical TF-IDF+LR (baseline)"), ("b1_balanced_weights", "Classical TF-IDF+LR (balanced)")]:
    model_file = "models/c2_baseline.joblib" if run_name == "c2_baseline" else f"models/{run_name}.joblib"
    model = joblib.load(model_file)
    preds = model.predict(eval40["narrative"])
    classical_preds[run_name] = preds
    acc = accuracy_score(eval40["desk"], preds)
    f1 = f1_score(eval40["desk"], preds, labels=config.DESKS, average="macro", zero_division=0)
    rows.append({
        "router": label,
        "heldout_accuracy": b1.loc[run_name, "accuracy"],
        "heldout_macro_f1": b1.loc[run_name, "macro_f1"],
        "heldout_misroutes_per_1000": round((1 - b1.loc[run_name, "accuracy"]) * 1000),
        "eval40_accuracy": round(acc, 3),
        "eval40_macro_f1": round(f1, 3),
        "eval40_misroutes_per_1000": round((1 - acc) * 1000),
        "est_misroutes_per_1000_real_mix": round(real_mix_misroutes(eval40["desk"], preds)),
    })
    with mlflow.start_run(run_name=f"c4_eval40_{run_name}"):
        mlflow.set_tag("router", "classical")
        mlflow.log_param("model_file", model_file)
        mlflow.log_param("eval_set", f"eval40 for learner {config.LEARNER_ID}")
        mlflow.log_metric("accuracy_eval40", acc)
        mlflow.log_metric("macro_f1_eval40", f1)
        mlflow.log_metric("misroutes_per_1000", (1 - acc) * 1000)

acc = accuracy_score(llm["true_desk"], llm["llm_desk"])
f1 = f1_score(llm["true_desk"], llm["llm_desk"], labels=config.DESKS, average="macro", zero_division=0)
rows.append({
    "router": f"LLM ({config.LLM_MODEL}, prompt v1)",
    "heldout_accuracy": None, "heldout_macro_f1": None, "heldout_misroutes_per_1000": None,  # too many calls for 4000 rows
    "eval40_accuracy": round(acc, 3),
    "eval40_macro_f1": round(f1, 3),
    "eval40_misroutes_per_1000": round((1 - acc) * 1000),
    "est_misroutes_per_1000_real_mix": round(real_mix_misroutes(llm["true_desk"], llm["llm_desk"])),
})

table = pd.DataFrame(rows)
print(table.T.to_string())
table.to_csv(os.path.join(config.RESULTS_DIR, "c4_comparison_table.csv"), index=False)

# per desk: how many of the 5 did each router get right
per_desk = pd.DataFrame({"true_desk": eval40["desk"],
                         "classical_balanced_ok": classical_preds["b1_balanced_weights"] == eval40["desk"],
                         "llm_ok": llm["llm_desk"] == llm["true_desk"]})
per_desk_table = per_desk.groupby("true_desk")[["classical_balanced_ok", "llm_ok"]].sum().astype(int)
print("\nCorrect out of 5, per desk:")
print(per_desk_table)
per_desk_table.to_csv(os.path.join(config.RESULTS_DIR, "c4_per_desk_eval40.csv"))

# save side by side answers (useful for gate + bonus)
side = eval40[["complaint_id", "desk"]].copy()
side["classical_balanced"] = classical_preds["b1_balanced_weights"]
side["llm_v1"] = llm["llm_desk"].values
side.to_csv(os.path.join(config.RESULTS_DIR, "c4_eval40_side_by_side.csv"), index=False)
