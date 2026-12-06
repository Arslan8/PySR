"""Post-fit structural audit for the single-return float32 subset."""

import argparse
import json
import subprocess
from pathlib import Path

import tree_sitter_cpp
from tree_sitter import Language, Parser, Query, QueryCursor

# Audited correspondences from probe.cpp's public API calls to source members.
SOURCE = "libraries/AP_Math/vector2.cpp"
BINDINGS = {"x": 0, "y": 1, "v.x": 2, "v.y": 3}
LINES = {"norm2": 24, "dot2": 50, "cross2": 57}


def binary(op, left, right):
    if op not in ("+", "-", "*", "/"):
        raise ValueError("unsupported operation")
    if op in ("+", "*") and left > right:
        left, right = right, left
    return (op, left, right)


def source_tree(node):
    spelling = node.text.decode()
    if node.type in ("identifier", "field_expression") and spelling in BINDINGS:
        return ("var", BINDINGS[spelling])
    if node.type == "parenthesized_expression":
        return source_tree(node.named_children[0])
    if (
        node.type == "call_expression"
        and node.child_by_field_name("function").text == b"(T)"
    ):
        # This specialization casts an already-float expression to float.
        args = node.child_by_field_name("arguments").named_children
        if len(args) == 1:
            return source_tree(args[0])
    if node.type == "binary_expression":
        return binary(
            node.child_by_field_name("operator").text.decode(),
            source_tree(node.child_by_field_name("left")),
            source_tree(node.child_by_field_name("right")),
        )
    raise ValueError(f"unsupported source expression {spelling}")


def model_tree(node):
    kind, value, children = node
    if kind == "variable":
        return ("var", value)
    if kind == "primitive" and len(children) == 2:
        return binary(value, *(model_tree(child) for child in children))
    raise ValueError("unsupported model node")


def audit(source, run):
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["config"]["precision"] != 32:
        raise ValueError("auditor supports float32 only")
    rev = manifest["source"]
    data = subprocess.check_output(["git", "-C", source, "show", f"{rev}:{SOURCE}"])
    lang = Language(tree_sitter_cpp.language())
    tree = Parser(lang).parse(data)
    definitions = QueryCursor(Query(lang, "(function_definition) @f")).captures(
        tree.root_node
    )["f"]
    records = []
    for name, line in LINES.items():
        (fn,) = [n for n in definitions if n.start_point.row + 1 == line]
        statements = fn.child_by_field_name("body").named_children
        if len(statements) != 1 or statements[0].type != "return_statement":
            raise ValueError("auditor expects exactly one return statement")
        upstream = source_tree(statements[0].named_children[0])
        model = json.loads((run / name / "model.json").read_text())
        learned = model_tree(model["models"][0]["tree"])
        records.append(
            {
                "task": name,
                "upstream": f"{rev}:{SOURCE}:{line}",
                "source_tree": upstream,
                "model_tree": learned,
                "structure_matches": upstream == learned,
            }
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.run), indent=2))
