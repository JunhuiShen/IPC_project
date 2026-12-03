#!/usr/bin/env python3
"""Check the stated properties sequentially, with fresh Lean runs and axiom audits."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
CORE_CLAIMS = {
    "lem:registration_complete": ("lemma", "Completeness of pair registration"),
    "lem:color_update_safe": ("lemma", "Safety of one color update"),
    "thm:collision_free_invariant": ("theorem", "Collision-free invariant"),
    "thm:pruning_complete": ("theorem", "Completeness under convex hull culling"),
    "lem:barrier_filtering": ("lemma", "Conservative barrier and friction filtering"),
    "lem:rigid_blue_box": ("lemma", "Conservative rigid body blue boxes"),
    "lem:rigid_arc_containment": ("lemma", "Containment of the accepted rotational trajectory"),
}


def lean_code(text):
    """Mask comments and strings, preserving line numbers and nested Lean comments."""
    result = []
    i = depth = 0
    string = False
    while i < len(text):
        if depth:
            if text.startswith("/-", i):
                depth += 1
                result.extend("  ")
                i += 2
            elif text.startswith("-/", i):
                depth -= 1
                result.extend("  ")
                i += 2
            else:
                result.append("\n" if text[i] == "\n" else " ")
                i += 1
        elif string:
            if text[i] == "\\" and i + 1 < len(text):
                result.extend("  ")
                i += 2
            else:
                string = text[i] != '"'
                result.append("\n" if text[i] == "\n" else " ")
                i += 1
        elif text.startswith("/-", i):
            depth = 1
            result.extend("  ")
            i += 2
        elif text.startswith("--", i):
            end = text.find("\n", i)
            if end == -1:
                end = len(text)
            result.extend(" " * (end - i))
            i = end
        elif text[i] == '"':
            string = True
            result.append(" ")
            i += 1
        else:
            result.append(text[i])
            i += 1
    return "".join(result)


def source_hashes():
    paths = sorted((ROOT / "Proofs").glob("*.lean"))
    paths += [ROOT / name for name in (
        "lean-toolchain", "lakefile.lean", "lake-manifest.json", "manifest.json",
        "check_proofs.py", "README.md", "PROPERTY_AUDIT.md",
    )]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def validate_sources(manifest):
    if manifest["schema_version"] != 2:
        raise ValueError("Expected the property-based manifest format")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest["source_revision"]["sha256"]):
        raise ValueError("Expected a SHA-256 identifier for the supplied revision")
    expected_files = {entry["file"] for entry in manifest["proofs"]}
    actual_files = {str(p.relative_to(ROOT)) for p in (ROOT / "Proofs").glob("P[0-9]*.lean")}
    if expected_files != actual_files:
        raise ValueError("Manifest does not exactly cover the numbered proof files")
    for path in (ROOT / "Proofs").glob("*.lean"):
        code = lean_code(path.read_text())
        forbidden = re.search(r"\b(sorry|admit|axiom|native_decide)\b", code)
        if forbidden:
            line = code[:forbidden.start()].count("\n") + 1
            raise ValueError(f"Forbidden proof shortcut {forbidden[0]} at {path.name}:{line}")
    for entry in manifest["proofs"]:
        text = (ROOT / entry["file"]).read_text()
        code = lean_code(text)
        names = re.findall(r"(?m)^theorem\s+(\w+)", code)
        if names != [entry["theorem"].split(".")[-1]]:
            raise ValueError(f"Expected exactly one main theorem in {entry['file']}")
        header = re.search(r"/\-![\s\S]*?\-/", text)
        normalized = " ".join(header[0].split()) if header else ""
        expected = [f"This Lean file checks the following {entry['claim_kind']}: {entry['claim_name']}.",
                    f"Statement checked: {entry['checked_statement']}",
                    f"Scope and assumptions: {entry['scope']}",
                    f"Lean declaration: `{entry['theorem']}`.",
                    f"Reference: {entry['source_reference']}"]
        if any(" ".join(part.split()) not in normalized for part in expected):
            raise ValueError(f"Property description and manifest disagree for {entry['file']}")
        if entry.get("proof_correspondence") and " ".join(
                f"Proof correspondence: {entry['proof_correspondence']}".split()) not in normalized:
            raise ValueError(f"Proof correspondence and manifest disagree for {entry['file']}")
        if "source_ranges" in entry or not entry["source_reference"]:
            raise ValueError(f"Expected a stable property reference for {entry['file']}")
        supporting = entry.get("supporting_declarations", [])
        if len(set([entry["theorem"], *supporting])) != len(supporting) + 1:
            raise ValueError(f"Repeated axiom-audit declaration for {entry['file']}")
        for declaration in supporting:
            short_name = declaration.removeprefix("ProofCheck.")
            if not declaration.startswith("ProofCheck.") or not re.search(
                    rf"(?m)^#print axioms (?:{re.escape(declaration)}|{re.escape(short_name)})$", code):
                raise ValueError(f"Missing supporting axiom audit for {declaration}")
    catalog = {entry["label"]: (entry["kind"], entry["name"]) for entry in manifest["named_claims"]}
    if catalog != CORE_CLAIMS or len(catalog) != len(manifest["named_claims"]):
        raise ValueError("Core lemma/theorem catalog differs from the expected properties")
    mapped = [entry for entry in manifest["proofs"] if entry["manuscript_label"]]
    if {entry["manuscript_label"] for entry in mapped} != set(CORE_CLAIMS) or len(mapped) != len(CORE_CLAIMS):
        raise ValueError("The core lemmas/theorems are not covered exactly once")
    for entry in mapped:
        if (entry["claim_kind"], entry["claim_name"]) != CORE_CLAIMS[entry["manuscript_label"]]:
            raise ValueError(f"Incorrect lemma/theorem identity for {entry['file']}")
    audit = manifest["property_audit"]
    audit_code = lean_code((ROOT / audit["file"]).read_text())
    audit_names = re.findall(r"(?m)^theorem\s+(\w+)", audit_code)
    if audit_names != [name.split(".")[-1] for name in audit["theorems"]]:
        raise ValueError("Property-audit declarations and manifest disagree")
    if (ROOT / "lean-toolchain").read_text().strip() != manifest["toolchain"]:
        raise ValueError("Toolchain and manifest disagree")


def run(command):
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    return result.returncode, result.stdout


def axiom_audit(theorem, output):
    name = re.escape(theorem)
    match = re.search(rf"'{name}' depends on axioms:\s*\[([^\]]*)\]", output)
    if match:
        axioms = [part.strip() for part in match[1].split(",") if part.strip()]
    elif re.search(rf"'{name}' does not depend on any axioms", output):
        axioms = []
    else:
        raise ValueError(f"Missing #print axioms output for {theorem}")
    unexpected = set(axioms) - ALLOWED_AXIOMS
    if unexpected:
        raise ValueError(f"Unapproved axioms in {theorem}: {sorted(unexpected)}")
    return axioms


def check_module(lake, file, theorems):
    """Build imports, check the source afresh, and audit every requested theorem."""
    started = time.perf_counter()
    result = dict(file=file, status="FAIL")
    module = file.removesuffix(".lean").replace("/", ".")
    stages = (("Lake build", [lake, "build", module]),
              ("Fresh Lean check", [lake, "env", "lean", file]))
    logs = []
    for stage, command in stages:
        code, output = run(command)
        logs.append("$ " + shlex.join(command) + "\n" + output)
        if code != 0:
            result["error"] = f"{stage} exited {code}"
            break
    else:
        try:
            result["theorem_axioms"] = {
                theorem: axiom_audit(theorem, output) for theorem in theorems
            }
            result["status"] = "PASS"
        except ValueError as exc:
            result["error"] = str(exc)
    result["seconds"] = round(time.perf_counter() - started, 3)
    return result, "\n\n".join(logs)


def save_report(report, results):
    pending = results / "report.json.tmp"
    pending.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    pending.replace(results / "report.json")
    lines = ["# Individual Lean checks", "", f"Status: **{report['status']}**", "",
             f"Toolchain: `{report['toolchain']}`", "",
             f"Base input revision SHA-256: `{report['source_revision']['sha256']}`", "",
             "Each row used a separate, fresh Lean invocation after building its imports.", "",
             "| File | Result | Axioms | Log |", "| --- | --- | --- | --- |"]
    amendments = report["source_revision"].get("amendments", [])
    if amendments:
        insertion = ["Current amendments:", ""] + [f"- {note}" for note in amendments] + [""]
        position = lines.index("Each row used a separate, fresh Lean invocation after building its imports.")
        lines[position:position] = insertion
    for entry in report["proofs"]:
        axioms = ", ".join(entry.get("axioms", [])) or "—"
        lines.append(f"| [{Path(entry['file']).name}](../{entry['file']}) | "
                     f"{entry['status']} | {axioms} | [{entry['id']}]({entry['log']}) |")
    audit = report.get("property_audit")
    if audit:
        lines += ["", "## Property interpretation checks", "",
                  f"Status: **{audit['status']}**. [Lean audit module](../{audit['file']}); "
                  f"[log]({audit['log']}).", ""]
        for name in audit.get("theorem_axioms", {}):
            lines.append(f"- `{name}`")
    lines += ["", "The descriptions and assumptions were reviewed in [PROPERTY_AUDIT.md](../PROPERTY_AUDIT.md)."]
    lines += ["", "These are mathematical proofs under the hypotheses in each theorem.",
              "See [README](../README.md) for the solver contracts and formalization scope.", ""]
    (results / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proofs", nargs="*", help="IDs or file stems, e.g. P06 or P06Registration")
    parser.add_argument("--lake", help="Path to the Lake executable")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text())
    validate_sources(manifest)
    selected = manifest["proofs"]
    if args.proofs:
        selected = []
        for name in args.proofs:
            matches = [entry for entry in manifest["proofs"] if name in
                       (entry["id"], Path(entry["file"]).stem, entry["file"])]
            if len(matches) != 1:
                parser.error(f"Unknown or ambiguous proof: {name}")
            if matches[0] not in selected:
                selected.append(matches[0])
    lake = args.lake or shutil.which("lake") or str(Path.home() / ".elan/bin/lake")
    if not Path(lake).is_file():
        parser.error("Lake not found; install the pinned Lean toolchain first")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    hashes = source_hashes()
    dependencies = json.loads((ROOT / "lake-manifest.json").read_text())
    mathlib = next(p for p in dependencies["packages"] if p["name"] == "mathlib")
    report = dict(status="running", checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  toolchain=manifest["toolchain"], mathlib_revision=mathlib["rev"],
                  source_revision=manifest["source_revision"],
                  source_sha256=hashes, named_manuscript_proofs=len(CORE_CLAIMS),
                  selected=[entry["id"] for entry in selected], proofs=[])
    save_report(report, results)
    for index, entry in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {entry['file']}", flush=True)
        outcome, log = check_module(lake, entry["file"],
                                    [entry["theorem"], *entry.get("supporting_declarations", [])])
        item = dict(entry, **outcome, log=entry["id"] + ".log")
        if item["status"] == "PASS":
            item["axioms"] = sorted({axiom for axioms in item["theorem_axioms"].values()
                                     for axiom in axioms})
        (results / item["log"]).write_text(log)
        report["proofs"].append(item)
        save_report(report, results)
        print(f"  {item['status']} ({item['seconds']}s)", flush=True)
        if item["status"] != "PASS":
            print(f"  {item['error']}; see results/{item['log']}", flush=True)
    audit_ok = True
    if not args.proofs:
        audit = manifest["property_audit"]
        print(f"[audit] {audit['file']}", flush=True)
        outcome, log = check_module(lake, audit["file"], audit["theorems"])
        audit_result = dict(outcome, log="property_audit.log")
        (results / audit_result["log"]).write_text(log)
        report["property_audit"] = audit_result
        audit_ok = audit_result["status"] == "PASS"
        print(f"  {audit_result['status']}; see results/{audit_result['log']}", flush=True)
    changed = source_hashes() != hashes
    report["sources_changed_during_run"] = changed
    passed = sum(entry["status"] == "PASS" for entry in report["proofs"])
    report["status"] = "PASS" if passed == len(selected) and audit_ok and not changed else "FAIL"
    save_report(report, results)
    print(f"{passed}/{len(selected)} individual proofs passed; report: results/report.md")
    if changed:
        print("Sources changed during checking; rerun before accepting these results.")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print(f"Check failed: {exc}", file=sys.stderr)
        sys.exit(1)
