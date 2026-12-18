# B2: Error analysis (model: b1_balanced_weights, normal stratified test split)

The model was wrong on 648 of 4,000 test complaints. I counted the mistakes for each pair of desks in both directions
(for example, Cards sent to Bank and Bank sent to Cards count as the same pair). The 5 complaints I read for each pair
are in `b2_misrouted_examples.txt`.

| Pair | Misroutes | Likely cause (from reading the 5 complaints) |
|---|---|---|
| Credit reporting / Debt collection | 235 | The same story fits both desks: a collection account on the credit report, or identity theft. The desk depends on which company the customer complained about, not on the words. For example, 7595099 is filed as Debt collection but quotes the credit reporting law (15 USC 1681s-2), and 8178597 starts with a debt collector's phone call but is really about fake accounts on the credit report. |
| Cards / Credit reporting | 108 | Card complaints where the problem is a late payment shown on the credit report. Words like "credit card", "statement" and "late payment" pull the model to Cards, but the customer filed it under Credit reporting (7909292 BOA card, 7912880 Target RedCard). |
| Bank and transfers / Cards | 58 | Debit cards, prepaid cards and credit cards use the same words ("card", "dispute", "unauthorized charge", "my account", "Bank of America"). Prepaid cards belong to the Cards desk but read like a bank account (8111606, 8440158), while debit card fraud on a checking account belongs to Bank (7576105). |

# Grouped re-split (complaints with the same first 60 characters stay on the same side)

In my normal stratified split, 940 of the 4,000 test complaints had an opening (first 60 characters) that also appeared in
the training data. In the grouped split, this number is 0.

| Model | Stratified split: acc / macro-F1 | Grouped split: acc / macro-F1 |
|---|---|---|
| Baseline (no class weights) | 0.861 / 0.693 | 0.861 / 0.702 |
| Balanced class weights | 0.838 / 0.752 | 0.831 / 0.741 |

**What this tells me:** for the balanced model the scores drop by about 0.01. So my first split was a little too optimistic,
because the model had already "seen" some templates in training. The effect is small. For the baseline, the change is within
normal noise (macro-F1 even went up a little, because the test set is a different 4,000 complaints and the small desks have very
few examples). Most repeated templates are Credit reporting letters, which the model gets right anyway. If these templates keep
coming in real traffic (credit repair letters do), the stratified number is a fair picture. If they do not, the grouped number
(about 0.74 macro-F1) is the safer number to promise Halden.
