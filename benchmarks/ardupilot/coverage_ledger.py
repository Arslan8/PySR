"""Join reviewed checkpoint evidence to the complete pinned source inventory."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

POSITIVE = {"sampled", "exhaustive", "source_comparison"}
KINDS = POSITIVE | {"mismatch", "unrecovered", "source_only"}


def identity(record):
    return record["path"], record["line"], record["body_hash"]


def build(inventory, checkpoints, catalogs, out):
    manifest = json.loads((inventory / "inventory.json").read_text())
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        definitions = sorted(map(json.loads, stream), key=identity)
    if len(definitions) != manifest["function_definitions"]:
        raise ValueError("incomplete source inventory")
    identities = {identity(row) for row in definitions}
    if len(identities) != len(definitions):
        raise ValueError("ambiguous source identity")
    by_definition = defaultdict(list)
    for catalog in catalogs:
        metadata = json.loads(catalog.read_text())
        if metadata["schema"] != 1 or metadata["revision"] != manifest["commit"]:
            raise ValueError("incompatible catalog schema or revision")
        artifacts = {}
        for name, digest in metadata["artifacts"].items():
            data = (checkpoints / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"changed evidence artifact {name}")
            artifacts[name] = (
                list(map(json.loads, data.splitlines()))
                if name.endswith(".jsonl")
                else json.loads(data)
            )
        for observation in metadata["observations"]:
            key = identity(observation["source"])
            if (
                key not in identities
                or observation["evidence"] not in KINDS
                or not observation["domain"]
            ):
                raise ValueError(f"invalid evidence mapping for {key}")
            record = artifacts[observation["artifact"]]
            for part in observation["record"]:
                record = record[part]
            if record is None:
                raise ValueError("empty evidence record")
            event = {k: v for k, v in observation.items() if k != "source"}
            if event in by_definition[key]:
                raise ValueError("duplicate catalog observation")
            by_definition[key].append(event)
    totals = Counter()
    areas = defaultdict(Counter)
    kinds = Counter()
    out.mkdir(parents=True, exist_ok=True)
    # Stable order and gzip timestamp keep independent regenerations comparable.
    joined = []
    for row in definitions:
        events = by_definition.get(identity(row), [])
        observed = {e["evidence"] for e in events}
        if observed & POSITIVE:
            status = "agreement_on_recorded_domain"
        elif observed & {"unrecovered", "mismatch"}:
            status = "attempted_without_agreement"
        else:
            status = "compared_only" if events else "unassessed"
        totals[status] += 1
        parts = Path(row["path"]).parts
        area = "/".join(parts[:2]) if parts[0] == "libraries" else parts[0]
        areas[area][status] += 1
        kinds.update(e["evidence"] for e in events)
        joined.append(
            json.dumps(
                {**row, "status": status, "observations": events}, separators=(",", ":")
            )
        )
    ledger = gzip.compress(("\n".join(joined) + "\n").encode(), mtime=0)
    (out / "coverage.jsonl.gz").write_bytes(ledger)
    summary = {
        "commit": manifest["commit"],
        "definition_count": len(definitions),
        "status_counts": totals,
        "evidence_record_counts": kinds,
        "by_area": dict(sorted(areas.items())),
        "files_with_parse_errors": manifest["files_with_parse_errors"],
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", required=True, type=Path)
    p.add_argument(
        "--checkpoints", type=Path, default=Path(__file__).parent / "checkpoints"
    )
    p.add_argument("--catalog", action="append", type=Path, required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    report = build(args.inventory, args.checkpoints, args.catalog, args.out)
    print(json.dumps(report["status_counts"], indent=2))
