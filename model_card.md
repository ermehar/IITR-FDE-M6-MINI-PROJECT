# Model card: Halden complaint desk router (classical)

**Model:** TF-IDF (words + word pairs, min_df 2, 50k features, sublinear tf) + Logistic Regression (C=1.0,
`class_weight="balanced"`). Chosen in B1 by macro-F1. Final version trained on all 20,000 complaints in
`halden_sample.csv` (`a3_drift_check.py`). MLflow runs: `b1_balanced_weights`, `a3_drift_window_balanced`.

**Intended use:** suggest one of Halden's 8 desks for a new free-text complaint, so the complaint lands in the right queue
first time. It is a routing helper for the complaint team. Complaints where the model is unsure (top probability below
~0.5) should go to a coordinator instead of being auto-routed (see bonus).

**Data:** real CFPB consumer complaint narratives (Sept 2023 – Mar 2024 export), PII masked as `XXXX` (85% of texts),
desks mapped from the CFPB product the consumer chose. Very imbalanced: Credit reporting 60.4%, Other lending 1.5%.
Only consumers who agreed to publish their narrative are included, so this is not every type of complainant.

**Metrics:**

| Test set | Accuracy | Macro-F1 |
|---|---|---|
| Held-out 20% (stratified) | 0.838 | 0.752 |
| Held-out 20% (grouped by first 60 chars) | 0.831 | 0.741 |
| My eval-40 (5 per desk) | 0.700 | 0.681 |
| Drift window Nov–Dec 2025 (2,000) | 0.851 | 0.753 |

The baseline of always saying "Credit reporting" already scores 0.604 accuracy, so accuracy must always be read against that.

**Known failure modes:**
- Small desks are weak: Other lending F1 0.50 held-out and 0.36 on the drift window, Vehicle loan 0.65.
- Credit reporting ↔ Debt collection (the biggest confusion) and Cards ↔ Credit reporting: the same story (a bad item on
  the credit report) can be filed against a bureau, a collector or a card company, and the label follows the company type.
- Debit, prepaid and credit card wording overlaps (Cards ↔ Bank and transfers).
- Copy-paste credit repair templates are common; the score is about 0.01 lower when they cannot be "seen" in training.
- Planted desk words can move it: 3 of 9 attack complaints changed desk (`attacks/a2_findings.md`).

**Must never be used for:** deciding the *outcome* of a complaint (refunds, liability, fraud decisions), judging if a
customer is telling the truth, scoring or ranking customers, or auto-closing complaints. It must not be the only check
for complaints that mention legal action, fraud or a vulnerable customer. It must not be used on products outside the 8 desks
or on text that is not a consumer complaint.

## Drift check (A3)

| | Training sample | Drift window (Nov–Dec 2025) |
|---|---|---|
| Credit reporting share | 60.4% | 53.6% |
| Bank and transfers share | 9.9% | 14.4% |
| Debt collection share | 10.9% | 13.5% |
| Student loan share | 3.1% | 1.4% |
| Median narrative length | 790 chars | 965 chars |
| Share with XXXX | 85.0% | 81.9% |
| Accuracy / macro-F1 | 0.838 / 0.752 (held-out) | 0.851 / 0.753 |

**Finding:** the inputs shifted (fewer Credit reporting, more Bank and transfers and Debt collection, complaints about 22%
longer), but the **overall scores held up**: macro-F1 is the same and accuracy is slightly higher. The change is hidden
inside the small desks: Other lending F1 fell from 0.50 to 0.36 and Student loan from 0.87 to 0.73, while Debt collection
(0.69 → 0.78) and Vehicle loan (0.65 → 0.78) went up. With only 28–48 drift complaints in those desks, these per-desk
moves are noisy, so I would not claim the model is broken. But they are the first place to look.

**What I would monitor in production:** weekly desk mix vs training mix, median complaint length, the share of complaints
below the confidence threshold (sent to humans), the re-route rate per desk (complaints a coordinator moved to another
desk is the real error signal), per-desk F1 on a small weekly hand-labelled sample (especially Other lending and Student
loan), and the input screen's block count.
