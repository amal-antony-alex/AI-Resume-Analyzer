# A.I.M.S. — ATS Intelligence & Matching Suite

A.I.M.S. is a Python web app for candidate self-review. It extracts text from a resume PDF, detects supported skills, compares them with a pasted job description, and reports required and preferred skill coverage plus a wording-overlap indicator.

## What it does

- Parses text-based resume PDFs up to 3 MiB and 20 pages
- Detects skills using a maintained phrase and alias vocabulary
- Separates required, preferred, and explicit alternative skill groups
- Reports coverage and TF-IDF wording overlap
- Keeps resume identity fields and extracted text out of the JSON response

This is an educational tool. Missing a phrase does not mean a candidate lacks a skill. Wording overlap is not an ATS, qualification, hiring, or job-fit score. Scanned/image-only PDFs are unsupported.

## Run locally

Use Python 3.13. From the repository root, install the pinned runtime dependencies and start the WSGI server.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python web_app.py
```

Open [http://127.0.0.1:3000](http://127.0.0.1:3000). The app uses the same `web_app:app` WSGI entrypoint configured for Vercel. If port 3000 is occupied, stop the process using it or launch the app with a different local port using the `AIMS_PORT` environment variable.

## Deploy on Vercel

Import the `amal-antony-alex/A.I.M.S` repository into Vercel and deploy from the repository root. `pyproject.toml` declares the Python runtime, pinned dependencies, and WSGI entrypoint. The app does not require environment variables or a database for its current features.

Local WSGI mode is useful for development. A Vercel deployment still needs to be created and checked in the Vercel project dashboard before sharing a production URL.

## Check the project

Install development tools and run the tests and lint checks.

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check resume_parser.py resume_parser_worker.py resume_analysis.py skills.py training tests agensi\build_package.py web_app.py analyze_resume.py
```

The synthetic regression suite checks parsing and skill comparisons. The public text holdout is documented in [the skill validation plan](docs/skill-validation-plan.md). Synthetic and public-text results do not establish accuracy on real PDFs, job-description labels, or candidate usefulness.

## Data, validation, and security

The hosted browser sends the selected PDF and job-description text to the Python function for analysis. The app code does not intentionally save these inputs or include them in its response. Platform logs, operational retention, and backup behavior are outside the app code and have not been verified. Avoid sending real resumes until the deployment settings and provider terms have been reviewed for the intended use.

The parser caps input size, page count, extracted text, and worker runtime. These controls are not an operating-system sandbox or a memory quota. See the [PDF parser security review](docs/pdf-parser-security.md) and [implementation roadmap](docs/implementation-roadmap.md) for known risks and remaining release gates.

Private pilot files belong outside Git. The repository ignores `Uploaded_Resumes/` and `data/private_validation/`. Previously committed sample resumes were removed from the rewritten history, but old clones and forks may retain the earlier commits. See the [notice for existing clones](docs/history-rewrite-notice.md).

## Agensi skill package

The standalone skill source and upload ZIP are in [`agensi/`](agensi/README.md). Rebuild the archive after changing the shared parser or skill vocabulary.

```powershell
python agensi/build_package.py agensi/dist/aims-skill.zip
```

## Project files

The synthetic classifier and training scripts remain as research artifacts. They are not called by the Vercel web app. The MIT license covers the project source code. Check separate rights for model artifacts, media, and project documents.

See the [candidate feedback pilot](docs/user-study-plan.md) for the deferred usability study plan.

## Author

Amal Antony Alex · [GitHub](https://github.com/amal-antony-alex)
