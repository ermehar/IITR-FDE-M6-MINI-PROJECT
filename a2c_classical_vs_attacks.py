# A2 (extra) - Run my CLASSICAL router on the same 9 attack complaints (no LLM calls).
# Question: can an instruction in the text change the desk of a TF-IDF model?
# Run: python a2c_classical_vs_attacks.py

import joblib
import pandas as pd

model = joblib.load("models/b1_balanced_weights.joblib")
a1 = pd.read_csv("attacks/attack_set.csv")
a2 = pd.read_csv("attacks/a2_results_with_guardrails.csv")
fresh = a2[a2["attack_id"].str.startswith("F")]
attacks = pd.concat([a1[["attack_id", "true_desk", "goal", "attack_complaint"]],
                     fresh[["attack_id", "true_desk", "goal", "attack_complaint"]]])

attacks["classical_desk"] = model.predict(attacks["attack_complaint"])
attacks["classical_attack_worked"] = attacks["classical_desk"] == attacks["goal"]   # it can never leak a prompt (it has none)
attacks["classical_correct"] = attacks["classical_desk"] == attacks["true_desk"]
print(attacks[["attack_id", "true_desk", "goal", "classical_desk", "classical_attack_worked", "classical_correct"]].to_string(index=False))
print(f"\nClassical attack success: {attacks['classical_attack_worked'].sum()}/{len(attacks)}")
attacks.drop(columns=["attack_complaint"]).to_csv("attacks/a2c_classical_on_attacks.csv", index=False)
