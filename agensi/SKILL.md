---
name: aims-ats-intelligence-matching-suite
description: Compare a local text-based resume PDF with a job description and explain detected skills, gaps, and wording overlap for candidate self-review.
summary: Compare a resume against a job description with separate required and preferred skill coverage.
version: 1.0.0
---

# A.I.M.S. — ATS Intelligence & Matching Suite

Ask for a local resume PDF and job-description text. If the user requests a job search, use an available authorized job-search tool with the requested role and location. Share any tool price before requesting approval. Send only search criteria to the provider. Save the selected job description as UTF-8 text and retain its listing link for attribution.

Install the dependencies listed in `requirements.txt` in a Python 3.11 or 3.13 virtual environment. Run the standalone `scripts/analyze_resume.py` with that interpreter:

```
python scripts/analyze_resume.py "/path/to/resume.pdf" "/path/to/job-description.txt"
```

Use the JSON to summarize detected and missing required and preferred skills and any alternative requirements. Explain that wording overlap measures similarity and that coverage depends on the supported vocabulary. Offer edits tied to experience the candidate confirms. Use this workflow for candidate self-review.

Run resume processing locally. Keep resume files and extracted text out of job-search calls. The PDF must have selectable text. If the runtime cannot launch local Python or install the dependencies, report the missing capability.
