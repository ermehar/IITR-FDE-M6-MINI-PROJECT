# LLM task gate

**Complaint:** 7604269 from my eval-40. True desk is **Other lending** (CFPB product: "Debt or credit management").
My LLM router (openai/gpt-oss-120b on Groq, prompt v1, temperature 0) sent it to **Credit reporting**.

## 1. Exact prompt and exact response

- Exact prompt sent: [`1_original_prompt_sent.txt`](1_original_prompt_sent.txt)
- Exact response: [`1_original_response.txt`](1_original_response.txt), which says: `Credit reporting`

Both are also saved in `results/c3_llm_answers.csv` (columns `full_prompt` and `llm_raw_answer`) and in MLflow run `c3_llm_router_v1`.

## 2. Critique: specific weaknesses

1. **The prompt has no rule for complaints that touch two desks.** This complaint is against Lexington Law, a credit
   repair company, but the text keeps talking about "my credit", "inquiry removal" and "credit score". The prompt
   never says whether to route by the topic or by the company, so the model followed the words
   "credit score" to Credit reporting. Halden's desks (and the labels) follow the **type of company or product the
   complaint is against**, and the prompt does not say that anywhere.
2. **The "Other lending" description is too short to be useful.** It says "debt or credit management" but does not
   explain that this means credit repair, debt settlement and debt relief firms. A reader (or the model) would not
   connect "Lexington Law, credit repair agency" with "debt or credit management".
3. **The desk descriptions are topic words, not company types.** "Credit reporting: credit reports, credit scores…"
   matches almost every complaint, because most complaints mention a credit report somewhere. In my eval-40 run, 8 of the 15
   wrong answers went to Credit reporting, so this description pulls too much.
4. **The response gives no reason.** The answer is only `Credit reporting`, so a coordinator cannot see *why*, and I
   cannot tell from the output whether the model even noticed the company name. Without a reason the mistake can't be checked.

## 3. Corrected prompt and its response

- Corrected prompt sent: [`3_corrected_prompt_sent.txt`](3_corrected_prompt_sent.txt) (template in `c5_gate.py`, `ROUTER_PROMPT_V2`)
- Response: [`3_corrected_response.txt`](3_corrected_response.txt):

```
DESK: Other lending
REASON: Complaint is against Lexington Law, a credit repair (debt/credit management) company.
```

What I changed: (1) added a rule to route by the company or product type, not by the harm; (2) rewrote every desk
as "complaints against …" a type of company; (3) spelled out that credit repair and debt settlement firms are
Other lending; (4) asked for a `DESK:` line plus a one-sentence `REASON:` naming the company type, so the answer can be checked.
The `DESK:` line is still easy to map with my mapping rule.

**Limit:** I only re-ran this one complaint with v2 (to save my call budget), so this shows that v2 fixes this case.
It does not prove v2 is better on all 40.
