#!/usr/bin/env python3
"""Verify dependency provenance, retained source notices and Python artifact coverage offline."""

import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile


def inventory_errors(repository, notices):
    table = notices.partition("## Dependency inventory\n")[2].partition("\n## ")[0]
    rows = {}
    for line in table.splitlines():
        columns = line.split("|", 3)
        if len(columns) == 4 and columns[0] == "":
            _, component, version, source = columns
            rows.setdefault(component.strip(), []).append((version.strip(), source))

    errors = []

    def check(component, revisions, *, version=None, link_revision=None, bundle_version=None):
        entries = rows.get(component, [])
        if len(entries) == 1:
            declared, source = entries[0]
            if (re.findall(r"\b[a-f0-9]{40}\b", declared) == revisions
                    and (version is None or declared.partition(";")[0] == version)
                    and (link_revision is None or re.findall(r"/(?:blob|tree)/([a-f0-9]{40})/", source) == [link_revision])
                    and (bundle_version is None or declared.endswith(f"; bundled in MLX Swift {bundle_version}"))):
                return
        errors.append("Stale dependency inventory row: " + component)

    def provenance(package):
        return json.loads((repository / "Packages" / package / "LLMINI_PROVENANCE.json").read_text())

    bootstrap = (repository / "scripts/bootstrap-llama-framework.sh").read_text()
    pins = dict(re.findall(r"^(llama_tag|llama_commit)=([\w.-]+)$", bootstrap, re.M))
    if {"llama_tag", "llama_commit"} <= pins.keys():
        check("Embedded llama.cpp / ggml", [pins["llama_commit"]], version=pins["llama_tag"])
    else:
        errors.append("Missing llama.cpp tag or commit in bootstrap")

    mlx = provenance("mlx-swift")
    check("MLX Swift", [mlx["revision"]], version=mlx["version"], link_revision=mlx["revision"])
    submodules = {}
    for entry in mlx["submodules"]:
        revision, path, tag = entry.split()
        submodules[path] = (revision, tag.removeprefix("(v").removesuffix(")"))
    for component, path in (("MLX C++ core", "Source/Cmlx/mlx"), ("MLX C bindings", "Source/Cmlx/mlx-c")):
        revision, version = submodules[path]
        check(component, [revision], version=version, link_revision=mlx["revision"])
    for component in ("fmt", "nlohmann/json", "Apple metal-cpp"):
        check(component, [], link_revision=mlx["revision"], bundle_version=mlx["version"])

    lm = provenance("LocalMLXLM")
    applied = [decision["revision"] for decision in lm["upstreamDecisions"] if decision["status"] in ("taken", "partial")]
    latest = applied[-1] if applied else lm["integratedUpstream"]["baseline"]["revision"]
    check("MLXLMCommon, MLXLLM, MLXVLM and MLXEmbedders", [lm["revision"], latest], link_revision=lm["revision"])
    for component, package in (("OpenComputerUseKit", "OpenComputerUse"), ("SwiftTerm", "SwiftTerm")):
        source = provenance(package)
        check(component, [source["revision"]], version=source.get("version"), link_revision=source["revision"])

    return errors


def audit(repository):
    notice_bytes = (repository / "THIRD_PARTY_NOTICES.md").read_bytes()
    notices = notice_bytes.decode()
    errors = inventory_errors(repository, notices)
    normalized = re.sub(r"\s+", " ", notices)
    for path in (repository / "Packages").rglob("*"):
        if path.is_file() and re.fullmatch(r"LICENSE(?:\.[a-z]+)?|COPYING(?:\.[a-z]+)?|NOTICE(?:\.[a-z]+)?", path.name, re.I):
            if re.sub(r"\s+", " ", path.read_text().strip()) not in normalized:
                errors.append("Missing local source notice: " + str(path.relative_to(repository)))
    resolved = json.loads((repository / "LLMini.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved").read_text())
    for pin in resolved["pins"]:
        if pin["state"]["revision"] not in notices:
            errors.append("Missing resolved Swift provenance: " + pin["identity"])
    manifest = json.loads((repository / "scripts/python-runtime-notice-provenance.json").read_text())
    distributions = {(entry["name"], entry["version"]): entry for entry in manifest["distributions"]}
    for path in (repository / "LLMini/Resources/ExternalAdapters").glob("*/requirements.lock"):
        for block in re.split(r"(?m)(?=^[\w.-]+==)", path.read_text()):
            match = re.match(r"([\w.-]+)==([^\s\\]+)", block)
            if not match:
                continue
            entry = distributions.get((match[1], match[2]))
            if entry is None or entry["sha256"] not in re.findall(r"--hash=sha256:([a-f0-9]+)", block):
                errors.append("Missing hash-bound Python notice: " + match[0])
    engine = (repository / "LLMini/Services/ExternalMLXEngine.swift").read_text()
    for name, version in re.findall(r'"(mlx(?:-lm)?)==([\d.]+)"', engine):
        if (name, version) not in distributions:
            errors.append("Missing base-worker notice: " + name + "==" + version)
    for entry in distributions.values():
        if not entry["notices"]:
            errors.append("Empty notice inventory: " + entry["name"])
        if f'`{entry["name"]}=={entry["version"]}`' not in notices or entry["sha256"] not in notices:
            errors.append("Missing Python inventory row: " + entry["name"])
        for notice in entry["notices"]:
            marker = ("<!-- python-license:" + notice["sha256"] + " -->\n``````text\n").encode()
            start = notice_bytes.find(marker)
            retained = notice_bytes[start + len(marker):start + len(marker) + notice["textBytes"]]
            if start < 0 or hashlib.sha256(retained).hexdigest() != notice["sha256"]:
                errors.append("Missing or altered Python notice: " + entry["name"] + ": " + notice["path"])
    for path in (repository / "LLMini/Resources/ExternalAdapters").glob("*/manifest.json"):
        adapter = json.loads(path.read_text())
        for filename, expected in adapter.get("bundledWheels", {}).items():
            wheel = path.parent / filename
            if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected:
                errors.append("Bundled wheel digest mismatch: " + filename)
            with zipfile.ZipFile(wheel) as archive:
                for name in archive.namelist():
                    if re.search(r"(?i)(^|/)(LICENSE[^/]*|NOTICE[^/]*)$", name):
                        if re.sub(r"\s+", " ", archive.read(name).decode().strip()) not in normalized:
                            errors.append("Missing bundled wheel notice: " + name)
    return {"pythonDistributions": len(distributions), "errors": sorted(set(errors))}


def main():
    result = audit(Path(__file__).resolve().parents[1])
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
