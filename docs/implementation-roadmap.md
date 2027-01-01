# Implementation roadmap

This roadmap consolidates the project improvements and release gates. Synthetic checks are useful for regression testing, but they do not establish real-resume accuracy or candidate benefit.

## Completed in the current local worktree

- PDF extraction has a 10 MB input limit, a 20-page limit, a 1 MB streamed-text output cap, a 10-second worker timeout, and an allowlisted worker environment. These controls do not provide an operating-system sandbox or memory quota.
- Streamlit's server upload limit is set to 10 MB and covered by a regression test that keeps it aligned with the parser's input limit.
- Resume name parsing supports Unicode letters and normalizes decomposed text to NFC. Synthetic parser tests cover accented names.
- Skill extraction has 35 synthetic regression cases. The evaluator reports precision, recall, F1, and required/preferred confusion counts. It handles explicit skill groups joined by “or,” including comma-separated options with a final “or,” as one coverage requirement. Regressions cover `.py` filename false positives, aliases, negated experience/prerequisite wording, helpful/beneficial wording classified as preferred, and trailing preference cues shared across skill lists.
- The required/preferred parser has regression tests for negation phrases including “no need to know” and “not a strict requirement.” Slash-separated and nested alternatives remain outside the supported syntax.
- The experience classifier is hidden from candidates. On 91 synthetic unseen-template examples, its accuracy was 5.49%, below the 28.57% majority-class baseline. Per-class precision/recall/F1 was Experienced 0/0/0 (31 examples), Fresher 0.3125/0.1923/0.2381 (26), and Intermediate 0/0/0 (34). The role prediction remains opt-in and experimental. It scored 1.0 precision, recall, and F1 for each of five classes on 51 synthetic role-blind examples, which reflects the generated dataset’s disjoint skill vocabularies. Reproduce these synthetic-only results with `python -m training.evaluate_synthetic_classifier_stress`.
- The source code has an MIT license. README notes that media, model artifacts, and project documents may have separate rights.
- Streamlit hosting and privacy terms are reviewed in [the Community Cloud review](streamlit-community-cloud-review.md). Upload, session, log, and backup retention details for this app remain unverified.
- The repository has a copy-ready [notice for existing clones](history-rewrite-notice.md) after the resume-history rewrite.
- Published commit `ce8bd49` passed [GitHub Actions](https://github.com/amal-antony-alex/AI-Resume-Analyzer/actions/runs/53153497513) on Python 3.11 and 3.13, including the parser-worker environment allowlist.

## Next work in order

1. **Resolve the Pillow finding.** Confirm Pillow 13.1.0 and its fix are published, update the pin, reinstall dependencies, and rerun `pip-audit` across runtime and development requirements. Keep the finding open until the audit output verifies the fixed version and no replacement advisories.
2. **Reduce PDF parser exposure.** Track the three `pdfminer.six` denial-of-service CVEs documented in the security review and verify a fixed release before upgrading. The path-traversal CVE currently targets `ImageWriter`, which the app does not call, but recheck it before adding image export. Before broad public uploads, either establish an appropriate operating-system sandbox with CPU and memory controls or keep uploads limited to a controlled local or private pilot.
3. **Set hosting conditions.** Before any real-resume upload, confirm the app’s actual sharing setting and clarify provider retention and User Content terms. Do not make a deletion guarantee based only on the session reset control. See the [hosting review](streamlit-community-cloud-review.md).
4. **Run labeled skill validation when consented data is available.** The owner has asked to use synthetic examples only for now. When that changes, collect owner-authorized examples, use two independent annotators, adjudicate ambiguous labels, and report aggregate metrics separately from synthetic results. Keep raw documents and consent records out of Git. See the [skill-validation plan](skill-validation-plan.md).
5. **Reevaluate classifiers on representative held-out data.** Keep role output experimental until per-class results on representative data support stronger claims. Reconsider whether experience prediction helps candidates before restoring it to the main flow. Do not use the synthetic scores as evidence of hiring utility.
6. **Run candidate feedback sessions later.** The owner asked to leave the study for later. Do not recruit or contact participants without authorization. When resumed, follow the [candidate feedback pilot](user-study-plan.md) and choose local or hosted use only after privacy gates are settled.
7. **Revisit parsing from observed failures.** Use synthetic or consented examples to find name, email, and skill misses. Add OCR only if scanned resumes are a demonstrated need. Expand evidence excerpts when pilot observations show the current excerpts are insufficient.
8. **Notify collaborators about old clones.** The notice is prepared, but no message has been sent. The owner can share the copy-ready text in `history-rewrite-notice.md` with collaborators who need to replace old clones.

## Current verification

The current checks pass with 213 tests, Ruff, compilation, `pip check`, and `git diff --check`. The latest pushed commit passed GitHub Actions on Python 3.11 and 3.13. Synthetic checks do not replace real-data validation.
