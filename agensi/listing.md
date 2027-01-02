# A.I.M.S. — ATS Intelligence & Matching Suite

Compare your text-based resume PDF with a job description. See which required and preferred skills appear in your resume, which were missed, and which requirements accept more than one technology. The tool also reports a wording-overlap indicator.

**Demo prompt**  
Compare my local resume PDF with this job description. Explain the required skills the tool found, show any alternatives, and suggest edits based on experience I can confirm.

**Runtime**  
Python 3.11 or 3.13, local file access, and permission to install the listed packages. A pasted job description works without a job-search account. Agents with an authorized job-search integration can retrieve a listing from search criteria before running the local analysis.

**Permissions**  
Read the two input files and run a local Python subprocess. Dependency installation requires package-index access. A job-search call, when requested, sends search criteria to the chosen provider and may incur a separately approved charge.

**Limitations**  
Designed for candidate self-review. Skill coverage depends on a maintained technology vocabulary and the wording in the posting. Scanned PDFs need separate OCR. Generic alternatives such as “Java or another object-oriented language” and complex nested alternatives need manual review.
