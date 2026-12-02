#!/usr/bin/env python3
"""Maintain LLMmini's String Catalogs.

  sync <DerivedData>     add every key the compiler extracted (SWIFT_EMIT_LOC_STRINGS=YES
                         build) to LLMini/Localizable.xcstrings; remove keys no longer in code
  merge <lang> <json>    write translations {"source key": "translation"} for one language
  merge-list <lang> <keys.json> <values.json>   the same from two aligned arrays
  missing <lang>         print untranslated keys for one language as JSON
  report                 translated / total per language
  audit                  report missing, empty, unfinished or malformed translations

Model-facing text (system prompts, tool descriptions, tool results) is never localized.
"""
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "LLMini" / "Localizable.xcstrings"
LANGUAGES = ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
             "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"]
NOT_TRANSLATED = {"LLMmini", "CTX", "GitHub", "person.crop.circle"}
FORMAT = re.compile(r"%%|%(\d+\$)?[-+ 0#]*\d*(\.\d+)?(lld|ld|llu|lu|d|u|@|f|e|g)")


def load(path=CATALOG):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"sourceLanguage": "en", "strings": {}, "version": "1.0"}


def save(catalog, path=CATALOG):
    text = json.dumps(catalog, ensure_ascii=False, indent=2, sort_keys=True, separators=(",", " : "))
    path.write_text(text + "\n", encoding="utf-8")


def needs_translation(key):
    return re.search(r"[^\W\d_]{2,}", FORMAT.sub("", key)) is not None and key not in NOT_TRANSLATED


def placeholders(text):
    """Argument types in argument order; positional ones (%2$@) are placed by number."""
    found = [(m.group(1), m.group(3)) for m in FORMAT.finditer(text) if m.group(0) != "%%"]
    if any(position for position, _ in found):
        return [kind for _, kind in sorted(found, key=lambda item: int((item[0] or "0$")[:-1]))]
    return [kind for _, kind in found]


def same_arguments(key, value):
    """Unnumbered placeholders must keep the key's order; numbered ones may move."""
    key_found = [(m.group(1), m.group(3), m.group(0)) for m in FORMAT.finditer(key) if m.group(0) != "%%"]
    value_found = [(m.group(1), m.group(3), m.group(0)) for m in FORMAT.finditer(value) if m.group(0) != "%%"]
    if len(key_found) != len(value_found):
        return False
    if any(position for position, _, _ in value_found):
        positions = [int(position[:-1]) if position else 0 for position, _, _ in value_found]
        if sorted(positions) != list(range(1, len(key_found) + 1)):
            return False
        numbered = sorted(value_found, key=lambda item: int((item[0] or "0$")[:-1]))
        return [re.sub(r"^%\d+\$", "%", spec) for _, _, spec in numbered] == [spec for _, _, spec in key_found]
    return [spec for _, _, spec in value_found] == [spec for _, _, spec in key_found]


def sync(derived):
    catalog = load()
    strings = catalog["strings"]
    found = set()
    for data in glob.glob(f"{derived}/Build/Intermediates.noindex/LLMini.build/**/*.stringsdata", recursive=True):
        for table, entries in json.load(open(data)).get("tables", {}).items():
            if table != "Localizable":
                continue
            for entry in entries:
                found.add(entry["key"])
    if not found:
        sys.exit("No compiler-extracted Localizable keys found; catalog left unchanged.")
    added = 0
    for key in sorted(found):
        if key not in strings:
            strings[key] = {} if needs_translation(key) else {"shouldTranslate": False}
            added += 1
    unused = sorted(key for key in set(strings) - found
                    if strings[key].get("extractionState") != "manual")
    for key in unused:
        del strings[key]
    save(catalog)
    print(f"keys in code {len(found)}, added {added}, removed {len(unused)}")
    for key in unused[:40]:
        print("  removed:", key)


def merge(language, path):
    assert language in LANGUAGES, language
    catalog = load()
    strings = catalog["strings"]
    translations = json.loads(Path(path).read_text(encoding="utf-8"))
    written, problems = 0, []
    for key, value in translations.items():
        if key not in strings:
            problems.append(f"unknown key: {key}")
            continue
        if not isinstance(value, str) or not value.strip():
            problems.append(f"empty or non-string translation: {key!r}")
            continue
        if not same_arguments(key, value):
            problems.append(f"placeholder mismatch: {key!r} -> {value!r}")
            continue
        strings[key].setdefault("localizations", {})[language] = {
            "stringUnit": {"state": "translated", "value": value}
        }
        written += 1
    for problem in problems:
        print("  ", problem)
    if problems:
        print("Catalog left unchanged.")
        sys.exit(1)
    save(catalog)
    print(f"{language}: wrote {written}")


def merge_list(language, order_path, values_path):
    """Translations as a JSON array aligned with a JSON array of keys."""
    keys = json.loads(Path(order_path).read_text(encoding="utf-8"))
    values = json.loads(Path(values_path).read_text(encoding="utf-8"))
    if len(keys) != len(values):
        sys.exit(f"{len(keys)} keys but {len(values)} translations")
    mapping = Path(values_path).with_suffix(".map.json")
    mapping.write_text(json.dumps(dict(zip(keys, values)), ensure_ascii=False), encoding="utf-8")
    merge(language, mapping)


def translation_problem(key, entry, language):
    localized = entry.get("localizations", {}).get(language, {})
    def units(value):
        if not isinstance(value, dict): return []
        if "stringUnit" in value: return [value["stringUnit"]]
        return [unit for child in value.values() for unit in units(child)]
    variations = units(localized)
    if not variations: return "missing or empty"
    for unit in variations:
        value = unit.get("value")
        if not isinstance(value, str) or not value.strip(): return "missing or empty"
        if unit.get("state") != "translated": return "not marked translated"
        if not same_arguments(key, value): return "placeholder mismatch"
    return None


def missing(language):
    strings = load()["strings"]
    keys = [k for k, v in strings.items()
            if v.get("shouldTranslate", True) and translation_problem(k, v, language)]
    print(json.dumps(keys, ensure_ascii=False, indent=1))


def report():
    strings = load()["strings"]
    total = sum(1 for v in strings.values() if v.get("shouldTranslate", True))
    for language in LANGUAGES:
        done = sum(1 for k, v in strings.items()
                   if v.get("shouldTranslate", True) and not translation_problem(k, v, language))
        print(f"{language:8} {done}/{total}")


def audit():
    problems = [(language, key, problem)
                for key, entry in load()["strings"].items() if entry.get("shouldTranslate", True)
                for language in LANGUAGES
                if (problem := translation_problem(key, entry, language))]
    for language, key, problem in problems[:50]:
        print(f"{language}: {problem}: {key!r}")
    print(f"{len(problems)} translation problems across {len(LANGUAGES)} languages")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"sync": sync, "merge": merge, "merge-list": merge_list, "missing": missing, "report": report, "audit": audit}[command](*args)
