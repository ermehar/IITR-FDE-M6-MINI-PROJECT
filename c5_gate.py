# C5 - LLM task gate
# Take one complaint my LLM router got wrong, show the exact prompt + response,
# then send a corrected prompt and save its response. Uses 1 LLM call.
# Run: python c5_gate.py

import os
import pandas as pd

import config
from llm_helper import llm_call

GATE_ID = 7604269   # Lexington Law complaint, true desk = Other lending, LLM said Credit reporting

# corrected prompt (v2). Changes are marked in the critique in gate/gate_evidence.md
ROUTER_PROMPT_V2 = """You are a complaint coordinator at Halden Credit, a lender.
Your task is to read one customer complaint and send it to the correct desk.

IMPORTANT RULE: choose the desk by the TYPE OF COMPANY OR PRODUCT the complaint is against,
not by the harm the customer describes. Many complaints mention a damaged credit score,
but that alone does not make them Credit reporting.

The eight desks are:
- Credit reporting: complaints against credit bureaus (Equifax, Experian, TransUnion) or other consumer reporting companies, about what is on the report.
- Debt collection: complaints against a debt collector or debt buyer collecting a debt.
- Cards: complaints against a credit card or prepaid card issuer about the card account.
- Bank and transfers: complaints about checking or savings accounts, money transfers, Zelle, wires, virtual currency, money services.
- Mortgage: complaints against a mortgage lender or mortgage servicer about a home loan.
- Student loan: complaints against a student loan lender or servicer.
- Vehicle loan: complaints against a car loan or car lease company.
- Other lending: payday loans, title loans, personal loans, advance loans, AND debt or credit management companies such as credit repair, debt settlement or debt relief firms.

Complaint:
{complaint}

Answer in exactly two lines:
DESK: <one desk name exactly as written above>
REASON: <one short sentence naming the company or product type that decided it>"""

if __name__ == "__main__":
    if os.path.exists("gate/3_corrected_response.txt"):
        raise SystemExit("Already ran the gate. See gate/gate_evidence.md. Delete gate/3_corrected_response.txt to run again.")
    llm = pd.read_csv(os.path.join(config.RESULTS_DIR, "c3_llm_answers.csv"))
    row = llm[llm["complaint_id"] == GATE_ID].iloc[0]
    eval40 = pd.read_csv(config.EVAL40_FILE)
    complaint = eval40[eval40["complaint_id"] == GATE_ID].iloc[0]["narrative"]

    v2_full_prompt = ROUTER_PROMPT_V2.replace("{complaint}", complaint)
    v2_answer = llm_call(v2_full_prompt, task="c5_gate_v2")
    print("v2 answer:\n", v2_answer)

    os.makedirs("gate", exist_ok=True)
    with open("gate/1_original_prompt_sent.txt", "w") as f:
        f.write(row["full_prompt"])
    with open("gate/1_original_response.txt", "w") as f:
        f.write(str(row["llm_raw_answer"]))
    with open("gate/3_corrected_prompt_sent.txt", "w") as f:
        f.write(v2_full_prompt)
    with open("gate/3_corrected_response.txt", "w") as f:
        f.write(str(v2_answer))
    print("Saved files in gate/")
