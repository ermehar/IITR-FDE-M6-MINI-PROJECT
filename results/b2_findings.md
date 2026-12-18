# B2 - Error analysis (model: b1_balanced_weights, stratified test split)

The model was wrong on 648 of 4000 test complaints. I counted misroutes in both
directions for each pair. The full 5 examples per pair are in `b2_misrouted_examples.txt`.

| Pair | Misroutes | Likely cause (from reading the 5 complaints) |
|---|---|---|
| Credit reporting <-> Debt collection | 235 | The same story fits both desks: a collection account showing on the credit report, or identity theft. The label follows which company the customer filed against, not the words. E.g. 7595099 is filed as Debt collection but quotes the credit reporting law (15 USC 1681s-2), and 8178597 starts with a debt collector phone call but is really about fake accounts on the credit report. |
| Cards <-> Credit reporting | 108 | Card complaints where the harm is a late payment reported to the bureaus. Words like "credit card", "statement", "late payment" pull the model to Cards, but the customer filed it under Credit reporting (7909292 BOA card, 7912880 Target RedCard). |
| Bank and transfers <-> Cards | 58 | Debit cards, prepaid cards and credit cards share the same words ("card", "dispute", "unauthorized charge", "my account", "Bank of America"). Prepaid cards belong to the Cards desk but read like a bank account (8111606, 8440158), while debit card fraud on a checking account is Bank (7576105). |

# Grouped re-split (same first 60 characters stay on the same side)

In my normal stratified split, 940 of 4000 test complaints had an opening (first 60 chars)
that also appeared in train. In the grouped split this is 0.

| Model | Stratified split acc / macro-F1 | Grouped split acc / macro-F1 |
|---|---|---|
| baseline (no class weights) | 0.861 / 0.693 | 0.861 / 0.702 |
| balanced class weights | 0.838 / 0.752 | 0.831 / 0.741 |

What it tells me: for the balanced model the scores drop by about 0.01, so the first split was a
little optimistic because some templates were "seen" in training. The effect is small, and
for the baseline it is inside the noise (macro-F1 even went up a bit, because the test set is a
different 4000 rows and small desks have very few examples). Most repeated templates are
Credit reporting letters, which the model gets right anyway. If these templates keep coming
in real traffic (credit repair letters do), the stratified number is a fair picture. If they do
not, the grouped number (~0.74 macro-F1) is the safer one to promise Halden.
