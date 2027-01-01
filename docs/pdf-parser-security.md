# PDF parser security review

Reviewed January 1, 2027. Recheck upstream advisories before public deployment because parser risks and fixed versions can change.

## Current controls

- `pdfminer.six` is pinned to `20260107`. This is newer than the `20251230` release that replaced unsafe pickle-backed CMap storage and addressed the reported arbitrary-code-execution issue.
- PDF bytes are capped at 10 MB before parsing, and extraction is limited to the first 20 pages.
- Text extraction runs in a separate Python process. The parent stops the worker after 10 seconds and reports a timeout. This contains CPU timeouts to the child process, but it is not an operating-system sandbox and provides no memory quota.
- The worker receives PDF bytes through standard input and returns extracted text through standard output. It does not intentionally write the PDF or extracted text to disk.

## Remaining known risk

Two advisories published in December 2026 report CPU denial-of-service conditions in `pdfminer.six` through `20260107`, the latest release available during this review. The advisory records do not list a patched version. The subprocess timeout reduces the duration of those CPU attacks, but it is a mitigation rather than an upstream fix. It does not eliminate memory-exhaustion risks or unknown parser vulnerabilities.

Until upstream fixes the reported issues or the app uses a stronger sandbox with CPU and memory limits, treat PDF uploads as untrusted and avoid exposing the parser to a broad public audience. The file-size, page, and time limits are defense-in-depth controls. They do not establish that arbitrary PDFs are safe.

## Sources

- [pdfminer.six release notes](https://github.com/pdfminer/pdfminer.six/releases), including the `20251230` CMap security fix
- [Maintainer advisory for insecure CMap deserialization](https://github.com/pdfminer/pdfminer.six/security/advisories/GHSA-f83h-ghpp-7wcc)
- [CVE-2026-152863 advisory](https://github.com/advisories/GHSA-vm9j-rg47-hq76)
- [CVE-2026-152864 advisory](https://github.com/advisories/GHSA-92fw-5x7q-93gm)
- [Python subprocess timeout behavior](https://docs.python.org/3/library/subprocess.html#subprocess.run)
