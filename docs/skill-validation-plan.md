# Skill-analysis validation plan

## Current evidence

The checked-in tests use synthetic text and phrase-level cases. They verify aliases, preferred-section handling, word boundaries, and required-skill coverage. They do not establish recall or precision on real resumes or job descriptions. No real-resume benchmark is currently checked into this repository.

The requirement model represents directly joined skill groups and comma-separated options with a final “or” as one-of groups, so any detected option satisfies one coverage item. Slash-separated or nested alternatives remain outside the supported syntax. Future labeled evaluations should include these phrases so this limitation can be measured.

`data/synthetic_skill_cases.json` contains 35 hand-authored resume and job-description cases, including alias and boundary checks, section headings, preference cues, negation, alternative groups, and conflicting classifications for the same skill. Run `python -m training.evaluate_synthetic_skill_cases` to produce aggregate micro and macro precision, recall, and F1 for resume extraction and required/preferred job skills, plus required/preferred classification confusion counts and macro F1. Missing skill predictions are counted as `not_extracted` in the classification confusion report. The current cases score 1.0 on each metric. This means the implementation matches these deliberately selected regression cases. It is not a representative sample and does not estimate real-document accuracy.

## Pilot data and consent

### Open PDF and posting pilot

The packaged command processed the [public edunham resume PDF](https://github.com/edunham/resume/blob/master/resume.pdf) with three listings from the [CC BY 4.0 Hiring-Bias dataset by Bogdan Szabo (re:cinq), 2026](https://github.com/re-cinq/hiring-bias/tree/main/data/jds). This is a single-PDF integration check and a three-posting manual review. The PDF and listings stay outside the package and Git.

- Junior fullstack. The parser correctly identifies TypeScript and REST API as required, React or NestJS as one required choice, and PostgreSQL, AWS, Terraform, Kubernetes, and Machine Learning as preferred within the supported vocabulary. The review exposed a clause leaking preference to later bullets, missing technical aliases, and missing support for explicit `and/or` alternatives.
- Junior Java. Java is detected. The generic alternative “another object-oriented programming language” needs manual review, so the displayed coverage only describes the named vocabulary.
- Senior fullstack. The parser identifies the named cloud and container alternatives and the added MongoDB, Jest, Vitest, and Playwright aliases. The model still treats the named stack and other unqualified mentions as required by default, including skills that may be illustrative or secondary. Review qualification language before acting on coverage.

The PDF produced selectable text and 13 recognized technologies. The pilot establishes end-to-end execution for this document. It leaves field-level accuracy, other layouts, scanned PDFs, and candidate usefulness open.

### Public resume text holdout

The [dotin annotated resume dataset](https://github.com/dotin-inc/resume-dataset-NER-annotations) publishes a CC0 holdout with 50 resume texts and substituted names and emails. The evaluator uses the publisher's skill and tool annotations and removes labeled names and emails before extraction. Keep the ZIP under the ignored `data/private_validation/` directory.

```powershell
python -m training.evaluate_public_resume_holdout data/private_validation/dotin.zip
```

The evaluated archive has SHA-256 `afa87cecf256ef8d4323444f3161364ea602893f6acd74a47285feda6b305890`. Of 1,040 annotated skill and tool spans, 76 mapped exactly to existing aliases. Fourteen documents had at least one mapped label. Micro precision was 74.6%, recall was 100.0%, and F1 was 85.5% against those mapped labels across the 50 documents. Precision may count unannotated mentions as errors, and recall covers only mapped labels. This run evaluates resume text extraction of known skills. PDF layout, required versus preferred job-description labels, and candidate usefulness need separate evidence.

Start with a small qualitative pilot of roughly 20–30 resume/job-description pairs. This size is useful for finding common failures and is not a statistically representative performance estimate.

- Use resumes supplied by their owners with explicit permission for this project’s analysis and anonymized aggregate reporting.
- Do not collect or commit raw resumes, names, email addresses, employer contact details, or consent records in this repository.
- Keep any temporary source files outside Git in access-controlled local storage. Delete them when the agreed pilot period ends or when a participant asks.
- Assign a random case ID. Store only manually annotated skill labels and model outputs in the benchmark sheet.
- Exclude a case if permission, source rights, or the participant’s identity cannot be verified.

## Annotation rubric

1. Two annotators independently list skills explicitly present in the resume. Do not infer a skill from a job title or from unrelated wording.
2. Two annotators independently label job-description skills as required or preferred based on explicit wording. Put ambiguous mentions in notes and adjudicate them before scoring.
3. Normalize labels to the canonical names in `skills.py`. Record the original phrase privately during annotation if it helps resolve a disagreement.
4. Compare extraction output with the adjudicated labels. Review false positives and false negatives by skill and by document format.

## Metrics and split

- Report micro and macro precision, recall, and F1 for resume-skill extraction and job-description-skill extraction.
- Report required/preferred classification confusion counts and macro F1 on mentions whose category was adjudicated. Count missed mentions as `not_extracted` and report false-positive skill mentions in the separate required/preferred set metrics.
- Keep the per-case counts for error analysis and publish only aggregate metrics.
- Group any train/evaluation split by person or source. Never split pages or paraphrases from the same resume across both groups.
- Include annotation agreement and the number of excluded or ambiguous cases.

## Recording results

`data/skill-validation-template.csv` is an empty label-only template. It deliberately has no raw text or personal information. Fill it only with anonymized labels and an independently assigned case ID after consent is recorded outside the repository. Add aggregate results and a data-collection date to the evaluation report. Keep synthetic regression results separate from this pilot.

For an actual pilot, make a private copy under the ignored `data/private_validation/` directory. Run `python training/evaluate_skill_benchmark.py data/private_validation/skill-benchmark.csv --output data/private_validation/metrics.json`. The evaluator refuses rows without consent and writes aggregate metrics without copying resume or job-description text into its output. Keep completed pilot data out of Git.
