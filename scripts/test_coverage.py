"""Describe actual skipped XCTest capabilities without enabling any opt-in."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

from build_documentation import atomic_write_text


def walk(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def coverage(summary, tree, catalog):
    mapping = {row["test"]: row for row in catalog}
    if len(mapping) != len(catalog):
        raise ValueError("Duplicate capability mapping")
    skipped = []
    for node in walk(tree):
        if node.get("nodeType") != "Test Case" or node.get("result") != "Skipped":
            continue
        identity = node["nodeIdentifier"].removesuffix("()")
        entry = mapping.get(identity)
        skipped.append({
            "test": identity,
            "capability": entry["capability"] if entry else "Unmapped skipped capability — review required",
            "activation": entry["activation"] if entry else "Unknown; inspect the test before enabling it.",
            "source": entry["source"] if entry else None,
            "mapped": entry is not None,
            "reasons": [n["name"] for n in walk(node) if n.get("nodeType") == "Skip Message"],
        })
    if len(skipped) != summary["skippedTests"]:
        raise ValueError(f"Skip count mismatch: tree {len(skipped)}, summary {summary['skippedTests']}")
    return {"passed": summary["passedTests"], "failed": summary["failedTests"],
            "skipped": summary["skippedTests"], "unmapped": sum(not r["mapped"] for r in skipped),
            "capabilities": skipped}


def markdown(report, result_path):
    lines = ["# Test coverage boundaries", "", f"Result bundle: `{result_path}`", "",
             f"Passed: {report['passed']}; failed: {report['failed']}; skipped: {report['skipped']}; "
             f"unmapped skips: {report['unmapped']}.", "",
             "These capabilities were not exercised by the skipped cases in this run. "
             "Passing unit tests do not establish real-model or native UI acceptance.", "",
             "The switches below are selectors, not complete launch commands. "
             "Use a private XCTest configuration with the isolated test host, disposable stores, "
             "required fixture/package paths and any exclusive-host/native-permission prerequisites "
             "specified in the linked test source. This reporter never enables them. "
             "The recorded skip reason is authoritative for this run, even when a selector was set. "
             "Exact test IDs, source paths and recorded reasons are in [coverage.json](coverage.json).", ""]
    groups = defaultdict(list)
    for row in report["capabilities"]:
        groups[row["capability"]].append(row)
    for name, rows in sorted(groups.items()):
        lines.extend([f"## {name}", "", f"Skipped cases: {len(rows)}.", ""])
        for activation in dict.fromkeys(row["activation"] for row in rows):
            count = sum(row["activation"] == activation for row in rows)
            lines.append(f"- {activation} ({count} skipped)")
        lines.extend(["", "Source: " + ", ".join(f"`{source}`" for source in
                      dict.fromkeys(row["source"] or "unknown" for row in rows)) + "."])
        lines.append("")
    if not groups:
        lines.extend(["No skipped cases were recorded. This says nothing about tests outside this selection.", ""])
    return "\n".join(lines)


def export(result_path, output_directory):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = {name: output_directory / name for name in ("summary.json", "test-tree.json", "coverage.json", "coverage.md")}
    originals = {name: path.read_bytes() if path.exists() else None for name, path in paths.items()}
    documents = {}
    for kind, name in (("summary", "summary.json"), ("tests", "test-tree.json")):
        raw = subprocess.check_output(["xcrun", "xcresulttool", "get", "test-results", kind, "--path", str(result_path)], text=True)
        documents[name] = json.loads(raw)
    catalog = json.loads(Path(__file__).with_name("test-capabilities.json").read_text())
    report = coverage(documents["summary.json"], documents["test-tree.json"], catalog)
    documents["coverage.json"] = report
    rendered = {name: json.dumps(value, ensure_ascii=False, indent=2) + "\n" for name, value in documents.items()}
    rendered["coverage.md"] = markdown(report, result_path)
    for name, text in rendered.items():
        atomic_write_text(paths[name], text, expected_original=originals[name])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export(args.result, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "capabilities"}))
