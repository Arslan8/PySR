"""Index source declarations at a git revision, including parser uncertainty."""

import argparse
import collections
import gzip
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

import tree_sitter_c
import tree_sitter_cpp
from tree_sitter import Language, Parser, Query, QueryCursor


def inventory(source, revision, out):
    commit = subprocess.check_output(
        ["git", "-C", source, "rev-parse", revision + "^{commit}"], text=True
    ).strip()
    parsers = {}
    for name, language in [("c", tree_sitter_c), ("cpp", tree_sitter_cpp)]:
        lang = Language(language.language())
        parsers[name] = Parser(lang), Query(lang, "(function_definition) @definition")
    roots = collections.Counter()
    uncertain = []
    total = 0
    files = 0
    out.mkdir(exist_ok=True, parents=True)
    tmp = out / "functions.tmp"
    with (
        subprocess.Popen(
            ["git", "-C", source, "archive", commit], stdout=subprocess.PIPE
        ) as proc,
        tarfile.open(fileobj=proc.stdout, mode="r|") as archive,
        gzip.open(tmp, "wt") as ledger,
    ):
        for member in archive:
            path = Path(member.name)
            if not member.isfile() or path.suffix not in {
                ".c",
                ".cpp",
                ".cc",
                ".cxx",
                ".h",
                ".hpp",
                ".hh",
                ".hxx",
                ".ino",
            }:
                continue
            files += 1
            parser, query = parsers["c" if path.suffix == ".c" else "cpp"]
            data = archive.extractfile(member).read()
            root = parser.parse(data).root_node
            if root.has_error:
                uncertain.append(str(path))
            for fn in QueryCursor(query).captures(root).get("definition", []):
                decl = fn.child_by_field_name("declarator")
                signature = (
                    " ".join(decl.text.decode(errors="replace").split())
                    if decl
                    else None
                )
                row = {
                    "path": str(path),
                    "line": fn.start_point.row + 1,
                    "end_line": fn.end_point.row + 1,
                    "signature": signature,
                    "parse_error": fn.has_error,
                    "body_hash": hashlib.sha256(fn.text).hexdigest(),
                }
                print(json.dumps(row), file=ledger)
                total += 1
                roots[path.parts[0]] += 1
        if proc.wait() != 0:
            raise RuntimeError("git archive failed")
    tmp.replace(out / "functions.jsonl.gz")
    summary = {
        "commit": commit,
        "parsed_files": files,
        "function_definitions": total,
        "by_top_level": roots,
        "files_with_parse_errors": len(uncertain),
    }
    (out / "inventory.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "parse-errors.txt").write_text("\n".join(uncertain) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    print(inventory(args.source, args.revision, args.out))
