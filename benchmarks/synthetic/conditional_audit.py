"""Summarize conditional proposal costs and trace selected models to search returns."""

import argparse
import json
from pathlib import Path


def audit(directory):
    rows = []
    for path in sorted(directory.glob("*/model.json")):
        saved = json.loads(path.read_text())
        winner = saved["models"][0]
        history = saved["history"]
        seeded = [e for e in history if "conditional_seeding" in e]
        sections = [e["conditional_seeding"] for e in seeded]
        winning_proposal_rounds = []
        for event in seeded:
            proposed = {s["id"] for s in event["conditional_seeding"]["proposals"]}
            assert proposed.issubset(event["guesses"])
            if winner["id"] in proposed and any(
                c["id"] == winner["id"] and c["supplied_guess"]
                for c in event["candidates"]
            ):
                winning_proposal_rounds.append(event["round"])
        rows.append(
            {
                "run": path.parent.name,
                "backend_evaluations": sum(e["evaluations"] for e in history),
                "seeder_seconds": sum(s["seconds"] for s in sections),
                "fragment_evaluations": sum(s["fragments_evaluated"] for s in sections),
                "branch_trials": sum(s.get("branch_trials", 0) for s in sections),
                "partitions_scored": sum(s["partitions_evaluated"] for s in sections),
                "proposals": sum(len(s["proposals"]) for s in sections),
                "selected_id": winner["id"],
                "selected_origin": winner["origin"],
                "selected_first_return_round": winner["round"],
                "selected_proposed_and_returned_rounds": winning_proposal_rounds,
                "description_length": winner["description_length"],
                "expanded_size": winner["expanded_size"],
            }
        )
    if not rows:
        raise ValueError("expected saved model directories")
    (directory / "audit.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
