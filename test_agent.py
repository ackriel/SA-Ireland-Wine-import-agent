"""
test_agent.py - Step 5 test: run the full agent (Gemma plans and calls the tools).

Usage (virtual environment active):
    python test_agent.py W2                       (a test wine from data/test_wines.csv)
    python test_agent.py sample_labels/photo.jpg  (a real label photo)
    python test_agent.py sample_labels/photo.jpg 95 14.99   (+ cellar price R95, target EUR 14.99)
    python test_agent.py W2 --ni                  (also compare with Northern Ireland)
"""
import csv
import sys
from pathlib import Path

from test_tools import row_to_label
from wine_agent import WineComplianceAgent, get_client


def show_step(step: dict) -> None:
    """Print each agent step as it happens, so you can watch the agent work."""
    kind = step["kind"]
    if kind == "thought":
        print(f"\n[{step['step']}] THINKING: {step['text'][:300]}")
    elif kind == "tool_call":
        print(f"\n[{step['step']}] CALLS TOOL: {step['tool']}({step['args']})")
    elif kind == "tool_result":
        print(f"[{step['step']}] RESULT: {str(step['result'])[:300]}...")
    elif kind == "revision":
        print(f"\n[{step['step']}] SAFEGUARD TRIGGERED - revising report: {step['issues']}")
    elif kind == "supervisor":
        print(f"\n[{step['step']}] SUPERVISOR: {step['message']}")
    elif kind == "fallback":
        print(f"\n[{step['step']}] FALLBACK: {step['message']}")
    elif kind == "error":
        print(f"\n[{step['step']}] ERROR: {step['message']}")
    elif kind == "final":
        print(f"\n[{step['step']}] FINAL REPORT written by {step['model']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    client = get_client()
    if client is None:
        sys.exit("No API key found in .env")
    agent = WineComplianceAgent(client)
    compare_ni = "--ni" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--ni"]
    target = sys.argv[1]
    kwargs = {}

    if Path(target).is_file():                          # a photo
        mime = {".png": "image/png", ".heic": "image/heic"}.get(Path(target).suffix.lower(), "image/jpeg")
        kwargs = {"images": [(Path(target).read_bytes(), mime)]}
        if len(sys.argv) > 2:
            kwargs["ex_cellar_zar"] = float(sys.argv[2])
        if len(sys.argv) > 3:
            kwargs["target_shelf_price_eur"] = float(sys.argv[3])
    else:                                               # a test wine ID such as W2
        with open("data/test_wines.csv", newline="", encoding="utf-8") as f:
            rows = {r["wine_id"]: r for r in csv.DictReader(f)}
        row = rows.get(target.upper()) or sys.exit(f"Unknown wine ID {target}")
        kwargs = {"label_facts": row_to_label(row)}
        if row["ex_cellar_zar"]:
            kwargs["ex_cellar_zar"] = float(row["ex_cellar_zar"])
        if row["target_shelf_price_eur"]:
            kwargs["target_shelf_price_eur"] = float(row["target_shelf_price_eur"])
        print(f"Scenario: {row['scenario_note']}")

    result = agent.run(on_step=show_step, compare_ni=compare_ni, **kwargs)
    print("\n" + "=" * 80 + "\n" + result["report"] + "\n" + "=" * 80)
    v = result["verification"]
    if v:
        print("SAFEGUARD CHECKS:", "PASSED" if v["passed"] else f"ISSUES {v['issues']}",
              f"({v['amounts_checked']} amounts, {v['citations_checked']} citations checked)")
