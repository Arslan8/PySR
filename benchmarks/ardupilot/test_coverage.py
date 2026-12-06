import gzip
import hashlib
import json

import pytest
from coverage_ledger import build


def test_join_keeps_failed_domains_and_pending_definitions(tmp_path):
    source = {"path": "a.cpp", "line": 1, "body_hash": "hash"}
    other = {**source, "line": 2}
    (tmp_path / "inventory.json").write_text(
        json.dumps(
            {"commit": "rev", "function_definitions": 2, "files_with_parse_errors": 0}
        )
    )
    with gzip.open(tmp_path / "functions.jsonl.gz", "wt") as f:
        for r in (source, other):
            print(json.dumps(r), file=f)
    artifact = tmp_path / "results.json"
    artifact.write_text('[{"failures":0},{"failures":1}]')
    catalog = {
        "schema": 1,
        "revision": "rev",
        "artifacts": {
            "results.json": hashlib.sha256(artifact.read_bytes()).hexdigest()
        },
        "observations": [
            {
                "source": source,
                "record": [i],
                "artifact": "results.json",
                "domain": str(i),
                "evidence": kind,
            }
            for i, kind in enumerate(("sampled", "mismatch"))
        ],
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    report = build(tmp_path, tmp_path, [path], tmp_path)
    assert report["status_counts"] == {
        "agreement_on_recorded_domain": 1,
        "unassessed": 1,
    }
    assert report["evidence_record_counts"] == {"sampled": 1, "mismatch": 1}
    artifact.write_text("[]")
    with pytest.raises(ValueError, match="changed evidence"):
        build(tmp_path, tmp_path, [path], tmp_path)
