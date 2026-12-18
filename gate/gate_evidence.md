# LLM task gate

**Complaint I chose:** 7604269 from my eval-40. The correct desk is **Other lending** (the CFPB product is "Debt or credit management").
My LLM router (openai/gpt-oss-120b on Groq, prompt v1, temperature 0) sent it to **Credit reporting**, which is wrong.

## 1. The exact prompt and the exact response

- Exact prompt I sent: [`1_original_prompt_sent.txt`](1_original_prompt_sent.txt)
- Exact response I got: [`1_original_response.txt`](1_original_response.txt), which says: `Credit reporting`

Both are also saved in `results/c3_llm_answers.csv` (columns `full_prompt` and `llm_raw_answer`) and in the MLflow run `c3_llm_router_v1`.

## 2. What is wrong with my prompt and the response

1. **My prompt does not say what to do when a complaint fits two desks.** This complaint is against Lexington Law, which is a
   credit repair company. But the text talks a lot about "my credit", "inquiry removal" and "credit score". My prompt never says
   whether to pick the desk by the topic or by the company. So the model saw the words "credit score" and picked Credit reporting.
   In Halden's data, the desk depends on the **type of company the customer is complaining about**, and my prompt does not say this anywhere.
2. **My description of "Other lending" is too short.** It only says "debt or credit management". It does not explain that this
   means credit repair, debt settlement and debt relief companies. So the model could not connect "Lexington Law, a credit repair
   agency" with "debt or credit management".
3. **My desk descriptions are topic words, not company types.** "Credit reporting: credit reports, credit scores..." matches
   almost every complaint, because most complaints mention a credit report somewhere. In my eval-40 run, 8 of the 15 wrong
   answers went to Credit reporting. So this one description pulls too many complaints.
4. **The response gives no reason.** The answer is just `Credit reporting`. A coordinator cannot see *why* it chose that, and I cannot
   tell if the model even noticed the company name. Without a reason, nobody can check the mistake.

## 3. My corrected prompt and its response

- Corrected prompt I sent: [`3_corrected_prompt_sent.txt`](3_corrected_prompt_sent.txt) (the template is `ROUTER_PROMPT_V2` in `c5_gate.py`)
- Response I got: [`3_corrected_response.txt`](3_corrected_response.txt):

```
DESK: Other lending
REASON: Complaint is against Lexington Law, a credit repair (debt/credit management) company.
```

What I changed:
1. I added a rule: pick the desk by the type of company or product, not by the harm.
2. I rewrote every desk as "complaints against..." a type of company.
3. I wrote clearly that credit repair and debt settlement companies belong to Other lending.
4. I asked for a `DESK:` line and a one-sentence `REASON:` line, so the answer can be checked.

The `DESK:` line is still easy to map with my mapping rule.

**Limit:** I ran the new prompt only on this one complaint, to save my call budget. So it shows that v2 fixes this case,
but it does not prove that v2 is better on all 40.
