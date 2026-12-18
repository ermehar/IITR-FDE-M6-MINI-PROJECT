# Halden Credit: Complaint desk router, case study

## Situation
Halden's coordinator reads every free-text complaint and sends it to one of 8 desks. A wrong desk means the complaint
waits in a re-route queue while the customer's response clock runs. I tested whether a router can do this, whether a
classical model or an LLM is better, and what happens when a complaint tries to manipulate the router.
Data: 20,000 real CFPB complaints. Credit reporting is 60.4% of them and Other lending only 1.5%.

## What I built
- A **classical router**: TF-IDF + logistic regression, 80/20 stratified split (seed 42), 4 tuning runs in MLflow.
- An **LLM router**: gpt-oss-120b on Groq (Gemini's free tier only gave 20 calls/day) with a role/task/desk-list/format
  prompt and a documented rule that maps the answer to a desk (unparseable answers counted as wrong; there were 0).
- A JSON holding-reply step, 6 attack complaints, an input screen + output check, a drift check and a hybrid test.
  146 LLM calls in total (cap 150).

## Results
| Router | Held-out acc / macro-F1 | Eval-40 accuracy | Eval-40 macro-F1 | Misroutes per 1,000 (eval-40) |
|---|---|---|---|---|
| Always "Credit reporting" | 0.604 / 0.09 | 0.125 | 0.03 | 875 |
| Classical, baseline | 0.861 / 0.693 | 0.575 | 0.562 | 425 |
| **Classical, balanced weights** | 0.838 / 0.752 | **0.700** | **0.681** | **300** |
| LLM, prompt v1 | not run (call limit) | 0.625 | 0.626 | 375 |

- **Read accuracy against 0.604.** Always picking the biggest desk already gets 60%, so 86% is only 26 points of real
  work, and most of that is Credit reporting. This is why I chose the winner by macro-F1: balanced weights *lowered*
  accuracy (0.861 → 0.838) but raised macro-F1 (0.693 → 0.752), because Other lending recall went from 7% to 51%.
- **Business observation:** on the same 40 complaints the LLM misroutes 75 more per 1,000 than the balanced classical router.
  Weighted to Halden's real desk mix that is about 172 vs 112 per 1,000, so at 1,000 complaints a day the LLM would put
  about **60 extra complaints a day** into the re-route queue, and it would need 1,000 API calls a day when the free Groq limit is 100.
- **Error analysis:** the top confusions are Credit reporting ↔ Debt collection (235), Cards ↔ Credit reporting (108) and
  Bank ↔ Cards (58). The same story ("a wrong item on my credit report") is filed against a bureau, a collector or a card
  company, and the label follows the company type. 8 of the LLM's 15 errors went to Credit reporting for this reason.
  A grouped re-split (no shared 60-char openings across sides; there were 940 in my first test set) cut macro-F1 by only
  about 0.01, so templates inflated my first split a little, not a lot.
- **Reply step:** 40/40 outputs were valid JSON with the 3 fields, but a reply is only as right as the routed desk.
- **Bonus (hybrid):** sending low-confidence complaints to the LLM made eval-40 accuracy *worse* (0.70 → 0.675). On the 17
  unsure complaints the classical router was right 7 times and the LLM 5. Unsure complaints should go to a human, not the LLM.

## What I would deploy
The **balanced classical router**, auto-routing only when its confidence is ≥ 0.5 (76% of held-out traffic, 91% accurate on
that part) and sending the rest to a coordinator. It is cheaper, has no daily limit, can't leak a prompt, and scored higher here.
**The number that would change my mind:** the LLM's misroutes per 1,000. If a better prompt (my v2 fixed the gate case)
brought it clearly below the classical 300 on a bigger test than 40 (the gap now is only 3 complaints), I would use the
LLM for the unsure 24%. **Who is hurt when it fails:** customers in the small desks (Other lending, Vehicle loan), mostly
payday or title loan borrowers, whose complaints get pulled into the huge Credit reporting queue and wait longest.

## Risks
- **Where each fails:** the classical router fails on small desks and mixed stories; the LLM fails by following topic words
  ("credit score") instead of the company type, and it **followed 6/6 planted instructions**.
- **Guardrail cost:** my regex screen blocked 0/40 clean eval complaints and 10/20,000 in the sample (about 0.5 a day at
  1,000/day, each costing a coordinator a manual read and a delay). It took attack success from 6/6 to 0/6, so it was
  worth it, but 2 of 3 *new* attacks with different wording got through. A word list gives false confidence.
- Eval-40 is small, so the router ranking has wide error bars.

## What I would monitor
Every week: desk mix vs training, median length, share sent to humans, re-route rate per desk, per-desk F1 on a small
hand-labelled sample (Other lending and Student loan fell on the Nov–Dec 2025 drift window even though overall macro-F1
held at 0.753), screen block count, and any LLM output that fails the desk check.
