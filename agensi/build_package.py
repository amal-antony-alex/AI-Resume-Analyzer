"""Build the single-skill Agensi ZIP from an explicit source allowlist."""

import argparse
import ast
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("skills", "resume_parser", "resume_parser_worker", "resume_analysis", "analyze_resume")
DEPENDENCIES = {"numpy", "scipy", "scikit-learn", "joblib", "pdfminer.six"}


def standalone_script() -> str:
    sections = ["from __future__ import annotations"]
    for name in MODULES:
        source = (ROOT / f"{name}.py").read_text(encoding="utf-8")
        lines = source.splitlines(keepends=True)
        for node in reversed(ast.parse(source).body):
            internal_import = isinstance(node, ast.ImportFrom) and node.module in {*MODULES, "__future__"}
            entry_point = isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
            unused_analysis = name == "resume_analysis" and (
                isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name != "text_overlap_score"
                or isinstance(node, ast.Import)
                or isinstance(node, ast.ImportFrom) and node.module in {"dataclasses", "pathlib"}
            )
            if internal_import or entry_point or unused_analysis:
                start = min(
                    (decorator.lineno for decorator in getattr(node, "decorator_list", ())),
                    default=node.lineno,
                )
                del lines[start - 1 : node.end_lineno]
        section = "".join(lines)
        if name == "resume_parser":
            command = '[sys.executable, "-m", "resume_parser_worker"]'
            if command not in section:
                raise ValueError("The worker command changed. Update the standalone entry point.")
            section = section.replace(command, '[sys.executable, __file__, "--pdf-worker"]')
        elif name == "resume_parser_worker":
            section = section.replace("def main()", "def pdf_worker_main()")
        sections.append(f"# From {name}.py\n{section.strip()}")
    sections.append(
        'if __name__ == "__main__":\n'
        '    if sys.argv[1:] == ["--pdf-worker"]:\n'
        '        raise SystemExit(pdf_worker_main())\n'
        '    main()'
    )
    return "\n\n\n".join(sections) + "\n"


def build(destination: Path) -> None:
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pins = [line for line in requirements if line.partition("==")[0] in DEPENDENCIES]
    if len(pins) != len(DEPENDENCIES):
        raise ValueError("A skill dependency pin is missing or duplicated.")
    skill_root = ROOT / "agensi"
    scripts = skill_root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    standalone = standalone_script()
    (scripts / "analyze_resume.py").write_text(standalone, encoding="utf-8")
    (skill_root / "requirements.txt").write_text("\n".join(pins) + "\n", encoding="utf-8")
    (skill_root / "LICENSE").write_bytes((ROOT / "LICENSE").read_bytes())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as package:
        package.write(skill_root / "SKILL.md", "SKILL.md")
        package.write(skill_root / "LICENSE", "LICENSE")
        package.write(scripts / "analyze_resume.py", "scripts/analyze_resume.py")
        package.write(skill_root / "requirements.txt", "requirements.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
