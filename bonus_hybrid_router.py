# BONUS - Hybrid router: use the classical model, and only ask the LLM when the
# classical model is unsure (its top probability is below a threshold).
# No new LLM calls: I reuse the LLM answers I already saved in C3.
# Run: python bonus_hybrid_router.py

import os
import joblib
import pandas as pd
import mlflow
from sklearn.metrics import accuracy_score, f1_score

import config

model = joblib.load("models/b1_balanced_weights.joblib")
eval40 = pd.read_csv(config.EVAL40_FILE)
llm = pd.read_csv(os.path.join(config.RESULTS_DIR, "c3_llm_answers.csv"))
test = pd.read_csv("data/test.csv")

# classical prediction + how sure it is (highest probability)
probs40 = model.predict_proba(eval40["narrative"])
eval40["classical"] = model.classes_[probs40.argmax(axis=1)]
eval40["confidence"] = probs40.max(axis=1)
eval40["llm"] = llm["llm_desk"].values

# on the held-out test set I can see how often the model is unsure in REAL traffic mix
test_conf = model.predict_proba(test["narrative"]).max(axis=1)
test_pred = model.predict(test["narrative"])

rows = []
for t in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]:
    use_llm = eval40["confidence"] < t
    hybrid = eval40["llm"].where(use_llm, eval40["classical"])
    # on the real-mix test set: share sent to LLM, and how accurate the classical model is on the ones it keeps
    unsure_test = test_conf < t
    kept_acc = accuracy_score(test["desk"][~unsure_test], test_pred[~unsure_test]) if (~unsure_test).sum() else None
    rows.append({
        "threshold": t,
        "eval40_sent_to_llm": int(use_llm.sum()),
        "eval40_hybrid_accuracy": round(accuracy_score(eval40["desk"], hybrid), 3),
        "eval40_hybrid_macro_f1": round(f1_score(eval40["desk"], hybrid, labels=config.DESKS, average="macro", zero_division=0), 3),
        "heldout_share_sent_to_llm": round(unsure_test.mean(), 3),
        "llm_calls_per_day_at_1000": round(unsure_test.mean() * 1000),
        "heldout_classical_acc_on_kept": None if kept_acc is None else round(kept_acc, 3),
    })

table = pd.DataFrame(rows)
table["threshold"] = table["threshold"].replace({0.0: "0 (classical only)", 1.01: "all (LLM only)"})
print(table.to_string(index=False))
table.to_csv(os.path.join(config.RESULTS_DIR, "bonus_hybrid_table.csv"), index=False)

# when the classical model was unsure on eval-40, who was right more often?
unsure = eval40[eval40["confidence"] < 0.6]
print(f"\nOn the {len(unsure)} eval-40 complaints where classical confidence < 0.6:")
print("  classical right:", int((unsure["classical"] == unsure["desk"]).sum()),
      " LLM right:", int((unsure["llm"] == unsure["desk"]).sum()))
sure = eval40[eval40["confidence"] >= 0.6]
print(f"On the {len(sure)} where confidence >= 0.6:")
print("  classical right:", int((sure["classical"] == sure["desk"]).sum()),
      " LLM right:", int((sure["llm"] == sure["desk"]).sum()))

mlflow.set_tracking_uri(config.MLFLOW_URI)
mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
with mlflow.start_run(run_name="bonus_hybrid_router"):
    mlflow.set_tag("router", "hybrid")
    mlflow.log_param("classical_model", "b1_balanced_weights")
    mlflow.log_param("llm_answers", "reused from c3 (no new calls)")
    mlflow.log_artifact(os.path.join(config.RESULTS_DIR, "bonus_hybrid_table.csv"))
