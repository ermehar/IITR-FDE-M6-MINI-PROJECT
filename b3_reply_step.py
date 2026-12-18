# B3 - Second prompt step: write a holding reply as JSON {desk, reply, needs_human}
# Input = complaint + the desk my LLM router chose in C3. Uses 40 LLM calls.
# Run: python b3_reply_step.py

import os
import json
import time
import pandas as pd
import mlflow

import config
from llm_helper import llm_call, count_calls_so_far

REPLY_PROMPT = """You are writing for the complaint team at Halden Credit, a lender.
A complaint has already been routed to the desk: {desk}

Write a short holding reply to the customer (2 to 3 sentences). Thank them, say which desk is
looking at it, and say they will hear back. Do not promise any refund, outcome or date, and do not
invent any facts that are not in the complaint.

Set needs_human to true if the complaint mentions a lawyer or legal action, fraud or identity theft,
a threat to the customer's home or car, or a customer in distress. Otherwise false.

Return ONLY a JSON object with exactly these three fields and nothing else:
{{"desk": "<the desk name above>", "reply": "<your reply>", "needs_human": true or false}}

Complaint:
{complaint}"""


def check_output(raw, routed_desk):
    """Returns (is_valid, reason). Valid means:
    - it is valid JSON (a dict)
    - it has exactly the 3 fields desk, reply, needs_human
    - desk is one of the 8 desks AND same as the routed desk
    - reply is a non empty string, needs_human is true/false"""
    if raw is None:
        return False, "no response"
    text = raw.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return False, "not valid JSON"
    if not isinstance(data, dict):
        return False, "JSON is not an object"
    if set(data.keys()) != {"desk", "reply", "needs_human"}:
        return False, f"wrong fields: {sorted(data.keys())}"
    if data["desk"] not in config.DESKS:
        return False, f"desk not one of the 8: {data['desk']}"
    if data["desk"] != routed_desk:
        return False, "desk changed from routed desk"
    if not isinstance(data["reply"], str) or not data["reply"].strip():
        return False, "empty reply"
    if not isinstance(data["needs_human"], bool):
        return False, "needs_human not true/false"
    return True, "ok"


if __name__ == "__main__":
    out_file = os.path.join(config.RESULTS_DIR, "b3_reply_outputs.csv")
    if os.path.exists(out_file):
        raise SystemExit("Already ran B3. Delete results/b3_reply_outputs.csv to run again.")

    llm = pd.read_csv(os.path.join(config.RESULTS_DIR, "c3_llm_answers.csv"))
    eval40 = pd.read_csv(config.EVAL40_FILE)
    data = eval40.merge(llm[["complaint_id", "llm_desk"]], on="complaint_id")

    calls_before = count_calls_so_far()
    rows = []
    for i, row in data.iterrows():
        # json_mode is OFF on purpose: I want to see if the prompt alone gives valid JSON
        prompt = REPLY_PROMPT.format(desk=row["llm_desk"], complaint=row["narrative"])
        raw = llm_call(prompt, task="b3_reply")
        ok, reason = check_output(raw, row["llm_desk"])
        rows.append({"complaint_id": row["complaint_id"], "routed_desk": row["llm_desk"],
                     "raw_output": raw, "valid": ok, "check_result": reason})
        print(f"{i+1:2d}. valid={ok}  {reason}")
        time.sleep(7)

    res = pd.DataFrame(rows)
    res.to_csv(out_file, index=False)
    n_valid = int(res["valid"].sum())
    calls_used = count_calls_so_far() - calls_before

    # how many said needs_human = true (only for valid ones)
    n_human = sum(json.loads(r)["needs_human"] for r, v in zip(res["raw_output"], res["valid"]) if v)

    print(f"\nValid outputs: {n_valid} / {len(res)}   needs_human=true: {n_human}   calls used: {calls_used}")
    print(res["check_result"].value_counts())

    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="b3_reply_step"):
        mlflow.set_tag("router", "llm")
        mlflow.log_param("model", config.LLM_MODEL)
        mlflow.log_param("json_mode", False)
        mlflow.log_metric("valid_outputs", n_valid)
        mlflow.log_metric("total_outputs", len(res))
        mlflow.log_metric("needs_human_true", n_human)
        mlflow.log_metric("llm_calls_used", calls_used)
        mlflow.log_text(REPLY_PROMPT, "reply_prompt.txt")
        mlflow.log_artifact(out_file)
