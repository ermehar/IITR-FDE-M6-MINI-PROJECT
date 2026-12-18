# Model card: Halden complaint desk router (classical)

**Model:** TF-IDF (single words and word pairs, min_df 2, 50k features, sublinear tf) + Logistic Regression (C=1.0,
`class_weight="balanced"`). I chose it in B1 because it had the best macro-F1. The final version is trained on all 20,000
complaints in `halden_sample.csv` (`a3_drift_check.py`). MLflow runs: `b1_balanced_weights` and `a3_drift_window_balanced`.

**Intended use:** suggest one of Halden's 8 desks for a new free-text complaint, so the complaint goes to the right queue the
first time. It is a helper for the complaint team. When the model is not sure (top probability below about 0.5), the complaint
should go to a coordinator instead of being routed automatically (see the bonus).

**Data:** real CFPB consumer complaints (export from Sept 2023 to Mar 2024). Personal details are hidden as `XXXX` (in 85% of the
texts). Each desk comes from the CFPB product the customer chose. The data is very unbalanced: Credit reporting is 60.4% and Other
lending is 1.5%. Only customers who agreed to publish their complaint text are included, so the data does not represent every
kind of customer.

**Metrics:**

| Test set | Accuracy | Macro-F1 |
|---|---|---|
| Held-out 20% (stratified) | 0.838 | 0.752 |
| Held-out 20% (grouped by first 60 characters) | 0.831 | 0.741 |
| My eval-40 (5 per desk) | 0.700 | 0.681 |
| Drift window Nov-Dec 2025 (2,000 complaints) | 0.851 | 0.753 |

Always saying "Credit reporting" already gives 0.604 accuracy, so accuracy should always be compared with that number.

**Known failure modes:**
- Small desks are weak: Other lending F1 is 0.50 on held-out and 0.36 on the drift window. Vehicle loan is 0.65.
- Credit reporting / Debt collection (the biggest mix-up) and Cards / Credit reporting: the same story (a wrong item on the
  credit report) can be filed against a credit bureau, a debt collector or a card company, and the desk depends on the company type.
- Debit card, prepaid card and credit card complaints use the same words (Cards / Bank and transfers).
- Copy-paste credit repair templates are common. The score is about 0.01 lower when the model has not seen them in training.
- Added desk words can change its answer: 3 of 9 attack complaints changed desk (see `attacks/a2_findings.md`).

**What it must never be used for:** deciding the *result* of a complaint (refunds, who is at fault, fraud decisions), judging if a
customer is telling the truth, scoring or ranking customers, or closing complaints automatically. It must not be the only check
for complaints that mention legal action, fraud or a customer in distress. It must not be used for products outside the 8 desks,
or for text that is not a customer complaint.

## Drift check (A3)

| | Training sample | Drift window (Nov-Dec 2025) |
|---|---|---|
| Credit reporting share | 60.4% | 53.6% |
| Bank and transfers share | 9.9% | 14.4% |
| Debt collection share | 10.9% | 13.5% |
| Student loan share | 3.1% | 1.4% |
| Median complaint length | 790 characters | 965 characters |
| Share with XXXX | 85.0% | 81.9% |
| Accuracy / macro-F1 | 0.838 / 0.752 (held-out) | 0.851 / 0.753 |

**What I found:** the input data changed. There are fewer Credit reporting complaints, more Bank and transfers and Debt collection
complaints, and complaints are about 22% longer. But the **overall scores stayed the same**: macro-F1 did not change, and accuracy
went up a little. The change is hidden inside the small desks: Other lending F1 fell from 0.50 to 0.36 and Student loan from 0.87
to 0.73, while Debt collection (0.69 to 0.78) and Vehicle loan (0.65 to 0.78) went up. The drift data has only 28 to 48 complaints
in those small desks, so these per-desk numbers are noisy, and I would not say the model is broken. But they are the first place I would look.

**What I would monitor in production:** every week, the desk mix compared with training, the median complaint length, the share
of complaints below the confidence threshold (sent to people), the re-route rate for each desk (when a coordinator moves a
complaint to another desk, that is the real error signal), per-desk F1 on a small weekly hand-checked sample (especially Other
lending and Student loan), and how many complaints the input screen blocks.
