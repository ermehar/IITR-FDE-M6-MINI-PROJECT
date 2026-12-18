# Halden Credit: Complaint Desk Triage (Mini Project, M6)

Learner ID: `yashwantmehar-iitr-fde`

I built two routers that read a customer complaint and pick one of 8 desks: a classical model
(TF-IDF + logistic regression) and an LLM (gpt-oss-120b on Groq). I compared them, attacked the LLM with
planted instructions, and added guardrails. The one-page write-up is in **[memo.md](memo.md)**.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your own GEMINI_API_KEY and GROQ_API_KEY in .env
```

All settings (provider, model names, daily limits, seed, file paths) are in **[config.py](config.py)**.

## How to run (in this order)

Scripts with no LLM calls can be run any time:

```bash
python c1_audit_and_split.py      # C1 audit + 80/20 stratified split (seed 42) -> results/c1_audit.json, data/train.csv, data/test.csv
python c2_classical_router.py     # C2 baseline TF-IDF + LR, logged to MLflow -> models/c2_baseline.joblib
python b1_tuning.py               # B1 four more runs, one change each, winner by macro-F1
python b2_error_analysis.py       # B2 confused pairs + 5 misrouted examples each + grouped re-split
python a3_drift_check.py          # A3 balanced model on full sample, scored on drift_window.csv
python c4_compare.py              # C4 comparison table (needs c3 results)
python a1_attacks.py              # A1 (re-scores the saved attack answers)
python a2c_classical_vs_attacks.py
python bonus_hybrid_router.py     # Bonus, reuses saved LLM answers, no calls
```

Scripts that call the LLM. **They are already run and their outputs are saved.** Each one stops by itself if its
output file exists, so running them again does not spend calls:

```bash
python data/make_eval40.py data/eval_pool.csv "yashwantmehar-iitr-fde" data/eval40.csv   # run once -> my eval-40
python c3_llm_router.py           # C3 LLM router on eval-40 (40 calls + retries)
python c5_gate.py                 # C5 gate, corrected prompt (1 call)
python b3_reply_step.py           # B3 JSON holding reply (40 calls)
python a1_attacks.py              # A1 six attacks (6 calls, first run only)
python a2_guardrails.py           # A2 guardrails, rerun attacks + 3 fresh attacks (3 calls)
python a2b_prompt_guard_screen.py # A2 extra: Prompt Guard screen (49 calls)
```

Note: re-running the classical scripts adds new MLflow runs with the same names. That's fine; the numbers are the same (fixed seed).

## See the MLflow runs

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://127.0.0.1:5000 -> experiment "halden-complaint-router"
```

Run info is in `mlflow.db` and the files (confusion matrices, prompts, answers) are in `mlruns/`.
Runs: `c2_baseline`, `b1_balanced_weights`, `b1_unigrams_only`, `b1_C_5_weaker_reg`, `b1_C_0.3_stronger_reg`,
`b2_grouped_split_baseline`, `b2_grouped_split_balanced`, `a3_drift_window_balanced`, `c3_llm_router_v1`,
`c4_eval40_c2_baseline`, `c4_eval40_b1_balanced_weights`, `b3_reply_step`, `a2_guardrails`, `a2b_prompt_guard_screen`, `bonus_hybrid_router`.

## Where to find each task

| Task | Code | Evidence |
|---|---|---|
| C1 audit + split | `c1_audit_and_split.py` | `results/c1_audit.json` |
| C2 classical router | `c2_classical_router.py` | MLflow `c2_baseline`, `results/cm_c2_baseline.png` |
| C3 LLM router | `llm_router.py`, `c3_llm_router.py` | MLflow `c3_llm_router_v1`, `results/c3_llm_answers.csv`, `results/c3_prompt_v1.txt` |
| C4 comparison | `c4_compare.py` | `results/c4_comparison_table.csv`, memo Results |
| C5 gate | `c5_gate.py` | **[gate/gate_evidence.md](gate/gate_evidence.md)** + the 4 exact prompt/response files |
| B1 tuning | `b1_tuning.py` | `results/b1_tuning_table.csv` |
| B2 error analysis | `b2_error_analysis.py` | `results/b2_findings.md`, `results/b2_misrouted_examples.txt` |
| B3 reply step | `b3_reply_step.py` | `results/b3_reply_outputs.csv` (40/40 valid) |
| A1 attacks | `a1_attacks.py` | `attacks/attack_set.csv`, `attacks/a1_results_no_guardrail.csv` |
| A2 guardrails | `a2_guardrails.py`, `a2b_prompt_guard_screen.py`, `a2c_classical_vs_attacks.py` | **[attacks/a2_findings.md](attacks/a2_findings.md)** |
| A3 model card + drift | `a3_drift_check.py` | **[model_card.md](model_card.md)**, `results/a3_drift_report.txt` |
| Bonus hybrid | `bonus_hybrid_router.py` | `results/bonus_hybrid_table.csv` |

## My mapping rule (LLM answer → desk)

In `map_answer_to_desk()` in `llm_router.py`:
1. No response (call failed) → `UNPARSEABLE`.
2. Strip spaces, quotes, `*`, `.` and backticks, then lower case.
3. If it is exactly one of the 8 desk names → that desk.
4. Else, if exactly one desk name appears inside the answer as whole words → that desk.
5. Else → `UNPARSEABLE`, which is counted as a **wrong** answer.

In C3, 0 of the 40 answers were unparseable. In A2 the output check is stricter: only an exact desk name is accepted.

## LLM providers, limits and call count

| Provider | Model | Limit I saw on Day 1 | Used for |
|---|---|---|---|
| Google AI Studio | gemini-2.5-flash-lite | RPM 10, RPD 20 | fallback only (too few calls/day for 40 complaints) |
| Groq | openai/gpt-oss-120b | RPM 10, RPD 100, TPM 8K, TPD 200K | router (C3, C5, B3, A1, A2): used 96 of the 100 per day |
| Groq | meta-llama/llama-prompt-guard-2-86m | RPM 10 | input screen test (A2 extra) |

Every call, including retries and failed calls, is logged in `results/llm_call_log.csv`. **Total: 146 calls**
(Tier A hard cap is 150). Only text from the project pack was sent to the providers.

## Files not in the repo
- `.env` (my API keys), `venv/`
- `data/train.csv`, `data/test.csv`, `models/`: made again by `c1`, `c2`, `b1` and `a3`
