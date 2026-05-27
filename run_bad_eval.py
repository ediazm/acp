"""
Physics eval. Sends questions to a model, grades answers against rubrics via LLM judge.

Usage:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-...
    python physics_eval.py
"""

import json, sys, anthropic

MODEL = "claude-sonnet-4-20250514"
client = anthropic.Anthropic(api_key="PUT PASSWORD")

EVAL_FILE = sys.argv[1] if len(sys.argv) > 1 else "badEval.json"

with open(EVAL_FILE) as f:
    data = json.load(f)
    QUESTIONS = data if isinstance(data, list) else data.get("questions", data)


def ask(question: str) -> str:
    r = client.messages.create(
        model=MODEL, max_tokens=2048,
        messages=[{"role": "user", "content": f"Answer this physics question.\n\n{question}"}],
    )
    return r.content[0].text


def grade(question: str, rubric: dict, answer: str) -> dict:
    items = rubric["criteria"]
    criteria = "\n".join(f"- {c['name']} ({c['points']} pts): {c['description']}" for c in items)
    r = client.messages.create(
        model=MODEL, max_tokens=1024,
        messages=[{"role": "user", "content": f"""Grade this physics answer against the rubric.

Question: {question}

Rubric:
{criteria}

Answer: {answer}

Return ONLY JSON, no markdown fences:
{{"scores": {{"<name>": {{"score": <int>, "why": "<1 sentence>"}}}}, "total": <int>, "max": {sum(c['points'] for c in items)}}}"""}],
    )
    raw = r.content[0].text.strip().removeprefix("```json").removesuffix("```").strip()
    return json.loads(raw)


if __name__ == "__main__":
    from datetime import datetime

    OUTPUT_FILE = "eval.txt"
    total, maximum = 0, 0
    question_results = []

    for q in QUESTIONS:
        print(f"Running {q['id']}...")
        answer = ask(q["question"])
        result = grade(q["question"], q["rubric"], answer)
        t = result.get("total", 0)
        m = result.get("max", 0)
        total += t
        maximum += m
        question_results.append((q, answer, result, t, m))

    with open(OUTPUT_FILE, "w") as out:
        out.write("=" * 72 + "\n")
        out.write("  PHYSICS EVAL RESULTS\n")
        out.write(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Model: {MODEL}\n")
        out.write("=" * 72 + "\n\n")

        for q, answer, result, t, m in question_results:
            pct = int(t / m * 100) if m else 0
            bar = "█" * (pct // 5) + "░" * (20 - pct // 5)

            out.write(f"┌─ [{q['id']}] {q['domain'].replace('_', ' ').upper()}\n")
            out.write(f"│\n")
            out.write(f"│  Question:\n")
            out.write(f"│    {q['question']}\n")
            out.write(f"│\n")
            out.write(f"│  Answer:\n")
            for line in answer.strip().splitlines():
                out.write(f"│    {line}\n")
            out.write(f"│\n")
            out.write(f"│  Scores:\n")
            for name, info in result.get("scores", {}).items():
                label = name.replace("_", " ").title()
                out.write(f"│    {label:<30} {info['score']} pt(s)\n")
                out.write(f"│      → {info['why']}\n")
            out.write(f"│\n")
            out.write(f"│  Score: {t}/{m}  [{bar}] {pct}%\n")
            out.write(f"└{'─' * 70}\n\n")

        pct_total = int(total / maximum * 100) if maximum else 0
        bar_total = "█" * (pct_total // 5) + "░" * (20 - pct_total // 5)
        out.write("=" * 72 + "\n")
        out.write(f"  TOTAL SCORE:  {total}/{maximum}  [{bar_total}]  {pct_total}%\n")
        out.write("=" * 72 + "\n")

    print(f"\nDone! Results saved to {OUTPUT_FILE}  ({total}/{maximum}, {pct_total}%)")
