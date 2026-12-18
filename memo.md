# Halden Credit: Complaint Desk Router (Case Study)

## Situation
Halden Credit gets customer complaints as free text. A coordinator reads each one and sends it to one of 8 desks.
If a complaint goes to the wrong desk, it waits in a re-route queue and the customer waits longer. I had to find out
three things: can a program pick the right desk, is a classical ML model or an LLM better for this, and can someone
trick the router by hiding instructions inside a complaint.
The data is 20,000 real complaints from the US CFPB. It is very unbalanced: 60.4% are Credit reporting and only 1.5% are Other lending.

## What I built
- **Classical router:** TF-IDF + Logistic Regression. 80/20 split, stratified by desk, seed 42. I tried 4 more settings, all logged in MLflow.
- **LLM router:** gpt-oss-120b on Groq. (I started with Gemini, but its free limit was only 20 calls a day.) My prompt
  gives the role, the task, the 8 desks with a short description, and asks for only the desk name. A mapping rule turns
  the answer into a desk, and anything that does not match is counted as wrong (there were 0 such answers).
- Also a JSON holding-reply step, 6 attack complaints, 2 guardrails, a drift check and a hybrid test. I used 146 LLM calls in total (limit 150).

## Results
| Router | Held-out acc / macro-F1 | Eval-40 accuracy | Eval-40 macro-F1 | Misroutes per 1,000 (eval-40) |
|---|---|---|---|---|
| Always "Credit reporting" | 0.604 / 0.09 | 0.125 | 0.03 | 875 |
| Classical, baseline | 0.861 / 0.693 | 0.575 | 0.562 | 425 |
| **Classical, balanced weights** | 0.838 / 0.752 | **0.700** | **0.681** | **300** |
| LLM, prompt v1 | not run (call limit) | 0.625 | 0.626 | 375 |

- **Accuracy alone is misleading.** If I always say "Credit reporting" I already get 60.4% accuracy. So 86% is not as good as it
  sounds, because most of it comes from the big desk. That is why I picked the best model by macro-F1, which gives every desk the
  same weight. Balanced class weights made accuracy go *down* (0.861 to 0.838) but macro-F1 go *up* (0.693 to 0.752), because the
  model started finding Other lending complaints (recall went from 7% to 51%).
- **Business observation:** on the same 40 complaints, the LLM sends 75 more complaints per 1,000 to the wrong desk than the
  classical router. Using Halden's real desk mix, that is about 172 vs 112 per 1,000. So at 1,000 complaints a day, the LLM would
  add about **60 extra complaints a day** to the re-route queue. It would also need 1,000 API calls a day, but the free Groq limit is 100.
- **Error analysis:** the most mixed-up pairs are Credit reporting / Debt collection (235), Cards / Credit reporting (108) and
  Bank / Cards (58). The reason is that one story, like "a wrong item on my credit report", can be filed against a credit bureau,
  a debt collector or a card company. The correct desk depends on the type of company, not on the words. 8 of the LLM's 15
  mistakes went to Credit reporting because of this.
- **Re-split:** in my first split, 940 test complaints had the same first 60 characters as a training complaint (copy-paste
  templates). When I kept those groups on one side only, macro-F1 dropped by only about 0.01. So the templates made my first score
  look a little better, but not much.
- **Reply step:** 40 of 40 replies were valid JSON with the 3 fields. But a reply is only as good as the desk it was given.
- **Bonus (hybrid):** I sent the complaints where the classical model was unsure to the LLM. Accuracy got *worse* (0.70 to 0.675).
  On those 17 unsure complaints, the classical model was right 7 times and the LLM only 5. So unsure complaints should go to a person, not to the LLM.

## What I would deploy
I would deploy the **balanced classical router**. It routes a complaint by itself only when it is at least 50% sure. That covers
76% of complaints, and it is 91% correct on those. The other 24% go to a coordinator. It is free, has no daily limit, cannot leak a
prompt, and it scored better in my tests.
**What would change my mind:** the LLM's misroutes per 1,000. If a better prompt brought it clearly below the classical router's 300
on a bigger test than 40, I would use the LLM for the unsure 24%. Right now the gap is only 3 complaints, so it is not proven either way.
**Who gets hurt when it fails:** customers of the small desks (Other lending, Vehicle loan), for example payday and title loan
customers. Their complaints get pulled into the big Credit reporting queue and they wait the longest.

## Risks
- **Where each router fails:** the classical router is weak on small desks and on stories that fit two desks. The LLM follows topic
  words like "credit score" instead of the company type, and it **obeyed 6 out of 6 hidden instructions**.
- **What the guardrail cost:** my input screen wrongly blocked 0 of 40 clean eval complaints and 10 of 20,000 in the sample. That is
  about 0.5 a day at 1,000 complaints a day, and each one only costs a coordinator reading it by hand. It brought attack success from
  6/6 down to 0/6, so it was worth it. But 2 of 3 *new* attacks with different wording still got through, so a word-list screen
  can give false confidence.
- My eval-40 has only 40 complaints, so the comparison between routers is not very certain.

## What I would monitor
Every week: the desk mix compared to training, the median complaint length, how many complaints go to a person, the re-route rate
for each desk, per-desk F1 on a small hand-checked sample (Other lending and Student loan got worse on the Nov-Dec 2025 data, even
though the overall macro-F1 stayed at 0.753), how many complaints the screen blocks, and any LLM answer that fails the desk check.
