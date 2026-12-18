# C3 - Run my LLM router once on my eval-40 and log everything to MLflow
# Uses 40 LLM calls (+ retries if any). Run: python c3_llm_router.py

import os
import time
import pandas as pd
import mlflow
from sklearn.metrics import accuracy_score, f1_score

import config
from llm_router import ROUTER_PROMPT_V1, route_with_llm
from llm_helper import count_calls_so_far

out_file = os.path.join(config.RESULTS_DIR, "c3_llm_answers.csv")
if os.path.exists(out_file):
    # safety: I only want to run this ONCE (to not waste calls)
    raise SystemExit("c3_llm_answers.csv already exists, I already ran C3. Delete it to run again.")

eval40 = pd.read_csv(config.EVAL40_FILE)
calls_before = count_calls_so_far()

rows = []
for i, row in eval40.iterrows():
    full_prompt, raw, mapped = route_with_llm(row["narrative"], task="c3_router")
    rows.append({
        "complaint_id": row["complaint_id"],
        "true_desk": row["desk"],
        "llm_raw_answer": raw,
        "llm_desk": mapped,
        "correct": mapped == row["desk"],
        "full_prompt": full_prompt,
    })
    print(f"{i+1:2d}. true={row['desk']:<20} llm={mapped:<20} raw={raw!r}")
    time.sleep(7)  # Groq free limit is 10 requests per minute, so wait 7 sec

res = pd.DataFrame(rows)
res.to_csv(out_file, index=False)

acc = accuracy_score(res["true_desk"], res["llm_desk"])
macro_f1 = f1_score(res["true_desk"], res["llm_desk"], labels=config.DESKS, average="macro", zero_division=0)
n_unparseable = (res["llm_desk"] == "UNPARSEABLE").sum()
calls_used = count_calls_so_far() - calls_before

print(f"\nAccuracy: {acc:.3f}  macro-F1: {macro_f1:.3f}  unparseable: {n_unparseable}  calls used: {calls_used}")

# save the prompt template as a file too
with open(os.path.join(config.RESULTS_DIR, "c3_prompt_v1.txt"), "w") as f:
    f.write(ROUTER_PROMPT_V1)

mlflow.set_tracking_uri(config.MLFLOW_URI)
mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
with mlflow.start_run(run_name="c3_llm_router_v1"):
    mlflow.set_tag("router", "llm")
    mlflow.log_param("provider", config.LLM_PROVIDER)
    mlflow.log_param("model", config.LLM_MODEL)
    mlflow.log_param("temperature", 0)
    mlflow.log_param("prompt_version", "v1")
    mlflow.log_param("eval_set", f"eval40 for learner {config.LEARNER_ID}")
    mlflow.log_metric("accuracy_eval40", acc)
    mlflow.log_metric("macro_f1_eval40", macro_f1)
    mlflow.log_metric("misroutes_per_1000", (1 - acc) * 1000)
    mlflow.log_metric("unparseable_answers", n_unparseable)
    mlflow.log_metric("llm_calls_used", calls_used)
    mlflow.log_text(ROUTER_PROMPT_V1, "prompt_v1.txt")
    mlflow.log_artifact(out_file)
print("Logged to MLflow run c3_llm_router_v1")
