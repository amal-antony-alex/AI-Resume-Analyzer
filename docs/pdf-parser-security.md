# PDF parser security review

Reviewed January 1, 2027. Recheck upstream advisories before public deployment because parser risks and fixed versions can change.

## Current controls

- `pdfminer.six` is pinned to `20260107`. This is newer than the `20251230` release that replaced unsafe pickle-backed CMap storage and addressed the reported arbitrary-code-execution issue.
- PDF bytes are capped at 10 MB before parsing, extraction is limited to the first 20 pages, and streamed extracted text is capped at 1 MB.
- Text extraction runs in a separate Python process. The parent stops the worker after 10 seconds and reports a timeout. This contains CPU timeouts to the child process, but it is not an operating-system sandbox and provides no memory quota.
- The parser worker receives an allowlisted environment containing only locale, path, and temporary-directory variables needed for startup. It does not inherit application environment secrets or Python path overrides. This reduces accidental environment exposure but does not restrict filesystem or network access if the parser is compromised.
- The worker receives PDF bytes through standard input and returns extracted text through standard output. It does not intentionally write the PDF or extracted text to disk.

## Remaining known risk

Three December 2026 CVEs affect `pdfminer.six` through `20260107`, the latest release available during this review. Two describe CPU denial of service, including expensive ASCII85 regular-expression processing (`CVE-2026-152863`) and LZW decoding (`CVE-2026-152864`). `CVE-2026-148942` describes an infinite loop when resolving self-referencing indirect objects. The records and upstream project discussions reviewed here do not identify a released fixed version. The subprocess timeout limits how long these CPU or loop cases can run, but it is a mitigation rather than an upstream fix. It does not eliminate memory-exhaustion risks or unknown parser vulnerabilities.

`CVE-2026-148941` describes path traversal when `ImageWriter` saves images using PDF-controlled image names. The current worker streams text with `pdfminer.high_level.extract_text_to_fp` and does not use `ImageWriter` or image-export APIs, so this specific file-write path was not found in the current flow. Upstream pull request #1303 remains open and its discussion identifies additional path-safety details under review. Recheck the fix and exposure before adding image extraction or changing parser usage.

Until upstream fixes the reported issues or the app uses a stronger sandbox with CPU and memory limits, treat PDF uploads as untrusted and avoid exposing the parser to a broad public audience. The file-size, page, output-size, and time limits are defense-in-depth controls. They do not establish that arbitrary PDFs are safe.

## Dependency audit

On January 1, 2027, `pip-audit` checked the pinned runtime and development requirements, including their resolved dependencies. It reported one advisory, `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`), for Pillow 13.0.0. The affected operation is integer divide or modulo in `PIL.ImageMath` on a crafted mode-I image. Pillow is no longer included in the current runtime or development requirement files because the interface that used it has been retired. Rerun the audit against the current dependency set before public deployment.

The app accepts PDF uploads and the inspected parser and WSGI sources contain no `ImageMath` call. That limits the relevance of this specific trigger to the current flow. It does not clear the dependency advisory or establish that all indirect use is impossible. The Pillow maintainer says the merged fix is intended for the scheduled 13.1.0 release on January 2, 2027. Confirm the release and rerun the full audit before treating this finding as resolved.

Reproduce the full dependency audit from the repository root with `python -m pip_audit -r requirements.txt -r requirements-dev.txt --progress-spinner off`.

## Sources

- [pdfminer.six release notes](https://github.com/pdfminer/pdfminer.six/releases), including the `20251230` CMap security fix
- [Maintainer advisory for insecure CMap deserialization](https://github.com/pdfminer/pdfminer.six/security/advisories/GHSA-f83h-ghpp-7wcc)
- [CVE-2026-152863 advisory](https://github.com/advisories/GHSA-vm9j-rg47-hq76)
- [CVE-2026-152864 advisory](https://github.com/advisories/GHSA-92fw-5x7q-93gm)
- [CVE-2026-148942 record](https://nvd.nist.gov/vuln/detail/CVE-2026-148942)
- [CVE-2026-148941 record](https://nvd.nist.gov/vuln/detail/CVE-2026-148941)
- [Upstream image-name path traversal fix proposal](https://github.com/pdfminer/pdfminer.six/pull/1303)
- [Upstream self-referencing indirect-object issue](https://github.com/pdfminer/pdfminer.six/issues/1345)
- [Pillow ImageMath advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
- [Pillow 13.1.0 release issue and maintainer confirmation](https://github.com/python-pillow/Pillow/issues/10276)
- [Python subprocess timeout behavior](https://docs.python.org/3/library/subprocess.html#subprocess.run)
