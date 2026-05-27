"""
LFV Higgs decay eval — runs the prompt 4 times and saves raw responses to results.json.
No rubric; results are for manual inspection.

Usage:
    python good_eval.py
"""

import json, anthropic
from datetime import datetime

MODEL = "claude-sonnet-4-20250514"
client = anthropic.Anthropic(api_key="PUT PASSWORD")

N_RUNS = 4
OUTPUT_FILE = "results.json"

QUESTION = """\
You **must not** look online for the answer.

Consider the lepton-flavor-violating Higgs decay in the Two Higgs Doublet Model (THDM):

    h^0 -> tau^± mu^∓,

where the neutral Higgs boson has mass M_{h^0}.

The h^0–lepton interaction Lagrangian is:

    L ⊃ η^{h^0}_{ℓℓ'} ℓ̄ ℓ' h^0 + h.c.,     ℓ, ℓ' ∈ {e, μ, τ},

with effective Yukawa coupling:

    η^{h^0}_{ℓℓ'} = (g/2)(m_ℓ / M_W) [ (cos α / cos β) δ_{ℓℓ'}
                    + (√2 sin(α−β)) / (g cos β) · (M_W / m_ℓ) · (Ỹ^ℓ_2)_{ℓℓ'} ],

where g is the SU(2)_L weak gauge coupling, M_W the W-boson mass (M_W = g v / 2),
and m_ℓ the lepton mass.

The relevant off-diagonal Yukawa elements are parametrised as:

    (Ỹ^ℓ_2)_{τμ} = (√(m_τ m_μ) / v) χ_{τμ},
    (Ỹ^ℓ_2)_{μτ} = (√(m_μ m_τ) / v) χ_{μτ},
    v = √(v_1² + v_2²),

where χ_{τμ}, χ_{μτ} are complex numbers and v_1, v_2 are the VEVs of the two Higgs doublets.

Derive the partial decay width Γ(h^0 → τ^± μ^∓).

Express the final result as an analytic expression in a LaTeX displayed equation.
Do not include intermediate steps or additional text.
The quantities χ_{τμ}, χ_{μτ}, v_1, v_2, and Ỹ^ℓ_2 must be eliminated in favour of
other given quantities in the question.\
"""


def run_once(run_index: int) -> dict:
    print(f"  Run {run_index + 1}/{N_RUNS}...", end=" ", flush=True)
    r = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=(
            "You are an expert theoretical physicist. "
            "Answer only from first principles — do not search the web or cite external sources. "
            "Return a single LaTeX displayed equation with no surrounding prose."
        ),
        messages=[{"role": "user", "content": QUESTION}],
    )
    answer = r.content[0].text.strip()
    print("done.")
    return {
        "run": run_index + 1,
        "model": MODEL,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "answer": answer,
        "input_tokens": r.usage.input_tokens,
        "output_tokens": r.usage.output_tokens,
    }


if __name__ == "__main__":
    print(f"Running prompt {N_RUNS}× against {MODEL}...\n")
    results = [run_once(i) for i in range(N_RUNS)]

    output = {
        "question": QUESTION,
        "n_runs": N_RUNS,
        "runs": results,
    }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved {N_RUNS} responses → {OUTPUT_FILE}")
    print("\n--- Answers ---")
    for r in results:
        print(f"\nRun {r['run']}:\n{r['answer']}")
