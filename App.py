"""Streamlit interface for A.I.M.S., the ATS Intelligence & Matching Suite."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from resume_analysis import (
    ModelArtifacts,
    ModelLoadError,
    build_skill_analysis_export,
    load_models,
    predict_resume,
    text_overlap_score,
)
from resume_parser import (
    MAX_PDF_BYTES,
    MAX_PDF_PAGES,
    PDFExtractionTimeoutError,
    ResumeData,
    parse_resume,
)
from skills import skill_gap_analysis

APP_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = MAX_PDF_BYTES

st.set_page_config(page_title="A.I.M.S. — ATS Intelligence & Matching Suite", layout="wide")


@st.cache_resource
def get_models() -> ModelArtifacts:
    return load_models(APP_DIR / "models")


def render_skill_analysis(resume: ResumeData, job_description: str) -> dict[str, object]:
    resume_skills = resume.skills
    result = skill_gap_analysis(resume_skills, job_description)
    required = result["required_skills"]
    preferred = result["preferred_skills"]

    required_alternatives = result["required_alternatives"]
    preferred_alternatives = result["preferred_alternatives"]
    if not required and not preferred and not required_alternatives and not preferred_alternatives:
        st.info("No skills from the analyzer’s current vocabulary were found in the job description.")
        return result

    if result["required_coverage"] is not None:
        st.metric("Required skill coverage", f"{result['required_coverage']:.1f}%")
    else:
        st.caption("No required skills were detected, so required coverage is unavailable.")
    if result["preferred_coverage"] is not None:
        st.metric("Preferred skill coverage", f"{result['preferred_coverage']:.1f}%")

    left, right = st.columns(2)
    with left:
        st.subheader("Required skills found in resume")
        found_required_alternatives = [
            f"One of {' or '.join(group['options'])} (matched: {', '.join(group['matched'])})"
            for group in result["matched_required_alternatives"]
        ]
        st.write(result["matched_required"] + found_required_alternatives or "None detected")
        st.subheader("Required skills not found")
        missing_required_alternatives = [
            f"One of {' or '.join(group)}" for group in result["missing_required_alternatives"]
        ]
        st.write(result["missing_required"] + missing_required_alternatives or "None")
    with right:
        st.subheader("Preferred skills found in resume")
        found_preferred_alternatives = [
            f"One of {' or '.join(group['options'])} (matched: {', '.join(group['matched'])})"
            for group in result["matched_preferred_alternatives"]
        ]
        st.write(result["matched_preferred"] + found_preferred_alternatives or "None detected")
        st.subheader("Preferred skills not found")
        missing_preferred_alternatives = [
            f"One of {' or '.join(group)}" for group in result["missing_preferred_alternatives"]
        ]
        st.write(result["missing_preferred"] + missing_preferred_alternatives or "None")

    st.caption(
        "Skill matches use a maintained phrase list. A missing item means the phrase was "
        "not detected in extracted resume text, not that you lack the skill. Job skills "
        "are treated as required unless the description clearly calls them preferred. "
        "Explicit skill groups joined by ‘or’, including comma-separated options with a "
        "final ‘or’, count as one alternative requirement."
    )
    found_skills = list(
        dict.fromkeys(
            result["matched_required"]
            + result["matched_preferred"]
            + [
                skill
                for group in result["matched_required_alternatives"]
                + result["matched_preferred_alternatives"]
                for skill in group["matched"]
            ]
        )
    )
    if found_skills:
        evidence_rows = [
            {"Detected skill": skill, "Resume text evidence": resume.skill_evidence.get(skill, "Phrase detected")}
            for skill in found_skills
        ]
        st.dataframe(pd.DataFrame(evidence_rows), hide_index=True, width="stretch")
    chart_rows = [
        {
            "Group": "Required",
            "Status": "Found",
            "Count": len(result["matched_required"])
            + len(result["matched_required_alternatives"]),
        },
        {
            "Group": "Required",
            "Status": "Not found",
            "Count": len(result["missing_required"])
            + len(result["missing_required_alternatives"]),
        },
        {
            "Group": "Preferred",
            "Status": "Found",
            "Count": len(result["matched_preferred"])
            + len(result["matched_preferred_alternatives"]),
        },
        {
            "Group": "Preferred",
            "Status": "Not found",
            "Count": len(result["missing_preferred"])
            + len(result["missing_preferred_alternatives"]),
        },
    ]
    chart = px.bar(pd.DataFrame(chart_rows), x="Group", y="Count", color="Status", barmode="group")
    st.plotly_chart(chart, width="stretch")
    return result


def run() -> None:
    st.title("A.I.M.S.")
    st.subheader("ATS Intelligence & Matching Suite")
    st.caption("An educational prototype for exploring resume text and job-description skills.")
    page = st.sidebar.selectbox("Menu", ["Analyze", "About and privacy"])

    if page == "About and privacy":
        st.header("About this prototype")
        st.write(
            "This project demonstrates PDF text extraction, phrase-based skill comparison, "
            "and an experimental job-role classifier trained on synthetic examples. It is not a hiring "
            "tool and does not establish a candidate’s qualifications."
        )
        st.subheader("Privacy")
        st.write(
            "The app processes the uploaded PDF in memory and does not intentionally write "
            "the PDF, extracted resume text, or analysis results to local disk. Use the clear "
            "button on the Analyze page to reset the current resume, job description, and "
            "analysis in this app session. That action does not establish deletion from "
            "provider logs or backups. Do not upload a resume unless you are comfortable "
            "with the host’s policies."
        )
        st.warning(
            "If hosted on Streamlit Community Cloud, its current terms limit personal-information "
            "processing to personal, non-commercial use and prohibit sensitive personal information. "
            "This app cannot determine whether a resume contains sensitive information. Verify the "
            "current provider terms before using real resumes."
        )
        st.markdown(
            "[Streamlit Terms of Use](https://streamlit.io/terms-of-use) · "
            "[Snowflake Privacy Notice](https://www.snowflake.com/en/legal/privacy/privacy-policy/)"
        )
        return

    input_generation = st.session_state.get("input_generation", 0)
    job_description = st.text_area(
        "Job description (optional)",
        height=200,
        placeholder="Paste a job description to compare its skills with the resume.",
        key=f"job-description-{input_generation}",
    )
    st.info(
        "If this app is hosted on Streamlit Community Cloud, its current terms limit "
        "personal-information processing to personal, non-commercial use and prohibit "
        "sensitive personal information. This prototype cannot identify sensitive content. "
        "Check the current provider terms before uploading a real resume."
    )
    upload = st.file_uploader(
        "Upload a text-based PDF resume (10 MB maximum)",
        type=["pdf"],
        key=f"resume-upload-{input_generation}",
    )
    if st.button(
        "Clear current inputs and analysis",
        disabled=upload is None and not job_description,
    ):
        st.session_state["input_generation"] = input_generation + 1
        st.session_state.pop("analysis_result", None)
        st.rerun()
    if upload is None:
        return

    pdf_bytes = upload.getvalue()
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        st.error("The PDF is larger than the 10 MB upload limit.")
        return
    try:
        resume = parse_resume(io.BytesIO(pdf_bytes))
    except PDFExtractionTimeoutError:
        st.error("PDF text extraction took too long and was stopped. Try a smaller or simpler PDF.")
        return
    except Exception:  # noqa: BLE001 - display a safe message for parser-library failures.
        st.error("The PDF could not be read. It may be damaged, password-protected, or unsupported.")
        return

    if not resume.text:
        st.warning(
            "No selectable text was found. Scanned/image-only PDFs are not supported. "
            f"The parser examines up to {MAX_PDF_PAGES} pages."
        )
        return

    st.subheader("Extracted details")
    st.write("**Name:**", resume.name)
    st.write("**Email:**", resume.email)
    st.write("**Skills detected:**", resume.skills or "None detected from the current vocabulary")

    if st.checkbox("Show experimental job-role prediction", value=False):
        st.warning(
            "This classifier was trained on synthetic template data, so its prediction is "
            "experimental and should not guide hiring or career decisions. It is excluded "
            "from the CSV export."
        )
        try:
            prediction = predict_resume(resume.text, get_models())
        except ModelLoadError as exc:
            st.error(str(exc))
        except Exception:  # noqa: BLE001 - keep experimental model errors out of the UI.
            st.error("The experimental job-role classifier could not analyze this resume.")
        else:
            st.metric("Experimental job-role category", str(prediction["role"]))

    analysis_result = build_skill_analysis_export(resume.skills)
    if job_description.strip():
        st.subheader("Job-description comparison")
        overlap = text_overlap_score(resume.text, job_description)
        st.metric("Text-overlap indicator", f"{overlap:.2f}%")
        st.caption(
            "This is TF-IDF wording overlap, not a qualification, ATS, or hiring score. "
            "Different phrasing can change the result."
        )
        skill_result = render_skill_analysis(resume, job_description)
        analysis_result = build_skill_analysis_export(
            resume.skills,
            text_overlap=overlap,
            skill_result=skill_result,
        )

    csv_bytes = pd.DataFrame([analysis_result]).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download skill analysis as CSV",
        data=csv_bytes,
        file_name="resume_analysis.csv",
        mime="text/csv",
    )

run()
