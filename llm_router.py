# llm_router.py
# My LLM router: the prompt + the rule that turns the LLM answer into one desk.

import re
import config
from llm_helper import llm_call

# Prompt v1 (role, task, context, format). {complaint} is replaced by the complaint text.
ROUTER_PROMPT_V1 = """You are a complaint coordinator at Halden Credit, a lender.
Your task is to read one customer complaint and send it to the correct desk.

The eight desks are:
- Credit reporting: credit reports, credit scores, credit bureaus (Equifax, Experian, TransUnion), wrong items on a report.
- Debt collection: debt collectors, collection calls or letters, debts the customer says they do not owe.
- Cards: credit cards and prepaid cards.
- Bank and transfers: checking or savings accounts, money transfers, Zelle, wire, virtual currency, money services.
- Mortgage: home loans and mortgages.
- Student loan: student loans and student loan servicers.
- Vehicle loan: car loans and car leases.
- Other lending: payday loans, title loans, personal loans, advance loans, debt or credit management.

Complaint:
{complaint}

Answer with only the desk name, exactly as written in the list above. No other words."""


def map_answer_to_desk(answer):
    """MY MAPPING RULE (documented in README):
    1. If the answer is None (call failed) -> UNPARSEABLE
    2. Clean it: remove spaces at ends, quotes, stars, full stop, and lower case it.
    3. If the cleaned answer is exactly one of the 8 desk names (case does not matter) -> that desk.
    4. Else if exactly ONE desk name appears inside the answer -> that desk.
    5. Else (no desk name, or more than one) -> UNPARSEABLE, which counts as a wrong answer.
    """
    if answer is None:
        return "UNPARSEABLE"
    clean = answer.strip().strip('"\'*.`').strip().lower()
    for desk in config.DESKS:
        if clean == desk.lower():
            return desk
    found = [d for d in config.DESKS if re.search(r"\b" + re.escape(d.lower()) + r"\b", clean)]
    if len(found) == 1:
        return found[0]
    return "UNPARSEABLE"


def route_with_llm(complaint, prompt_template=ROUTER_PROMPT_V1, task="router"):
    full_prompt = prompt_template.replace("{complaint}", complaint)
    raw = llm_call(full_prompt, task=task)
    return full_prompt, raw, map_answer_to_desk(raw)
