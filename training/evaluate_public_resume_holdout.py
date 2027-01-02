"""Score in-vocabulary skill extraction on dotin's published 50-resume XML holdout."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from skills import SKILL_ALIASES, extract_skills
from training.evaluate_skill_benchmark import score_skill_sets

SOURCE = "https://github.com/dotin-inc/resume-dataset-NER-annotations"
ALIASES = {
    " ".join(alias.casefold().split()): skill
    for skill, aliases in SKILL_ALIASES.items()
    for alias in aliases
}


def evaluate(archive: Path) -> dict:
    gold_rows = []
    predicted_rows = []
    annotated_spans = 0
    mapped_spans = 0
    with ZipFile(archive) as dataset:
        for member in sorted(dataset.namelist()):
            if not (member.startswith("set_aside_test_v2_50cvs/") and member.endswith(".xml")):
                continue
            root = ElementTree.fromstring(dataset.read(member))
            gold = set()
            segments = [root.text or ""]
            for label in root:
                wording = "".join(label.itertext())
                category = label.get("type")
                if category in {"Job Specific Skills", "Tech Tools"}:
                    annotated_spans += 1
                    match = ALIASES.get(" ".join(wording.casefold().split()))
                    if match:
                        mapped_spans += 1
                        gold.add(match)
                segments.extend([
                    " " if category in {"Name", "Email Address"} else wording,
                    label.tail or "",
                ])
            gold_rows.append(sorted(gold))
            predicted_rows.append(extract_skills("".join(segments)))
    if len(gold_rows) != 50:
        raise ValueError("Expected 50 documents in the published holdout")
    return {
        "source": SOURCE,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "documents": len(gold_rows),
        "annotated_skill_and_tool_spans": annotated_spans,
        "exact_alias_mapped_spans": mapped_spans,
        "scope": "Resume text only. Gold uses exact alias matches to source annotations. "
                 "Unmapped annotations and unannotated mentions limit interpretation.",
        "skill_extraction": score_skill_sets(gold_rows, predicted_rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(evaluate(parser.parse_args().archive), indent=2, sort_keys=True))
