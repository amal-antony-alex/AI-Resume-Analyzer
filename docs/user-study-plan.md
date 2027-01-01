# Candidate feedback pilot

## Goal

Learn whether early-career software applicants understand the skill comparison and can use its evidence to make a relevant resume edit. This is exploratory usability research, not evidence of employment outcomes or model accuracy.

## Participants and materials

- Recruit a small volunteer group of early-career software applicants. Do not contact anyone without the project owner's authorization.
- If sessions use Streamlit Community Cloud, recruit adults aged 18 or older. The current provider terms also limit personal-information processing to personal, non-commercial use and prohibit sensitive personal information. Do not collect or upload resumes containing sensitive personal information to Community Cloud. Confirm that the planned study fits the current terms before using a hosted app. A local session avoids Community Cloud terms but still requires consent and careful data handling.
- Let each participant choose a resume they own and a job description they are allowed to share, or offer synthetic examples.
- Explain that predictions are experimental and the overlap value is wording similarity.
- Ask separately before recording audio, video, screenshots, or any identifying information. A session can be run without recording.

## Session tasks

1. Upload a resume and paste a job description.
2. Find one required skill that the app detected and explain the resume text evidence.
3. Find one required skill marked not found and say what the label means.
4. Explain, in their own words, what the text-overlap indicator does and does not mean.
5. Make one edit they consider useful, then explain why they chose it.

## Questions

- Which result was easiest and hardest to understand?
- Did any skill look wrongly matched, missing, or incorrectly labeled preferred?
- Did the text-overlap indicator imply anything you did not expect?
- Which result would you act on, ignore, or verify manually?
- What information would you need before trusting or reusing the tool?

## Data handling

Record only anonymous task observations and issue categories unless a participant explicitly agrees to more. Do not put a resume, job description, contact details, or recording in Git. Delete temporary local files at the end of the session and follow any participant deletion request. The repository's CSV template is for labels only.

## Reporting

Summarize recurring comprehension and extraction issues, the number of sessions, and changes made. Do not claim that a small usability pilot proves model accuracy, hiring utility, or market demand.
