"""Export the demo's recorded answers to static JSON for the project site.

Runs the demo server in replay mode (no API key, no model calls) and asks every preset question with
every arm, the way the web demo does. The output, site/export/demo_answers.json, is committed;
site/scripts/build-data.mjs reads it next to demo/history.json and demo/memory.db.

    python site/scripts/export_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from recallgraph.server import create_app

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "export" / "demo_answers.json"


def main() -> None:
    app = create_app(ROOT / "demo", mode="replay")
    client = TestClient(app)
    info = client.get("/api/demo").json()
    answers = []
    for preset in info["presets"]:
        for arm in info["arms"]:
            body = {"question": preset["question"], "arm": arm, "budget": preset["budget"]}
            r = client.post("/api/ask", json=body)
            r.raise_for_status()
            a = r.json()
            answers.append(
                {
                    "question": a["question"],
                    "arm": a["arm"],
                    "budget": a["budget"],
                    "tight": preset["tight"],
                    "answer": a["answer"],
                    "abstained": a["abstained"],
                    "citations": a["citations"],
                    "invalid_citations": a["invalid_citations"],
                    "turns": [{"turn_id": t["turn_id"], "cited": t["cited"]} for t in a["turns"]],
                    "fact_ids": [e["id"] for e in a["graph"]["edges"]],
                    "facts_in_context": a["facts_in_context"],
                }
            )
    out = {
        "about": "Recorded demo answers, replayed by recallgraph.server in replay mode.",
        "today": info["today"],
        "model": info["model"],
        "arms": info["arms"],
        "stats": info["stats"],
        "presets": info["presets"],
        "answers": answers,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(answers)} answers")


if __name__ == "__main__":
    main()
