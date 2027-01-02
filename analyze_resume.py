"""Compare a local text-based resume PDF with a UTF-8 job description."""

import argparse
import json
from pathlib import Path

from resume_analysis import text_overlap_score
from resume_parser import PDFExtractionError, parse_resume
from skills import skill_gap_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resume", type=Path)
    parser.add_argument("job_description", type=Path)
    args = parser.parse_args()
    try:
        with args.job_description.open(encoding="utf-8-sig") as source:
            description = source.read(100_001)
        if not description.strip() or len(description) > 100_000:
            parser.error("Provide a job description of 1 to 100,000 characters.")
        resume = parse_resume(str(args.resume))
    except (OSError, UnicodeError, PDFExtractionError) as error:
        parser.error(str(error))
    if not resume.text:
        parser.error("No selectable text found. Supply a text-based PDF.")
    result = skill_gap_analysis(resume.skills, description)
    result["text_overlap_indicator"] = text_overlap_score(resume.text, description)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
