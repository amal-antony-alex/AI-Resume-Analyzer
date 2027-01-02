# Agensi skill package

This folder is the self-contained source and upload area for the Agensi skill.

- `SKILL.md` defines the agent workflow.
- `listing.md` contains the marketplace listing copy.
- `scripts/analyze_resume.py` is the standalone runtime bundled with the skill.
- `requirements.txt` contains the runtime dependency pins.
- `LICENSE` is included in the skill archive.
- `build_package.py` regenerates the standalone script from the shared analyzer modules and creates the ZIP.
- `dist/ai-resume-analyzer.zip` is the ready-to-upload package.

Build or refresh the package from the repository root with:

```powershell
python agensi/build_package.py agensi/dist/ai-resume-analyzer.zip
```

The app and skill share the analyzer implementation maintained in the repository root. The builder compiles those modules into the standalone script so the uploaded skill does not depend on the rest of this repository.
