"""Streamlit interface for the educational AI Resume Analyzer prototype."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from Courses import android_course, ds_course, ios_course, uiux_course, web_course
from resume_analysis import ModelArtifacts, ModelLoadError, load_models, predict_resume, text_overlap_score
from resume_parser import MAX_PDF_PAGES, ResumeData, parse_resume
from skills import skill_gap_analysis

APP_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

st.set_page_config(page_title="AI Resume Analyzer", layout="wide")


@st.cache_resource
def get_models() -> ModelArtifacts:
    return load_models(APP_DIR / "models")


def render_skill_analysis(resume: ResumeData, job_description: str) -> dict[str, object]:
    resume_skills = resume.skills
    result = skill_gap_analysis(resume_skills, job_description)
    required = result["required_skills"]
    preferred = result["preferred_skills"]

    if not required and not preferred:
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
        st.write(result["matched_required"] or "None detected")
        st.subheader("Required skills not found")
        st.write(result["missing_required"] or "None")
    with right:
        st.subheader("Preferred skills found in resume")
        st.write(result["matched_preferred"] or "None detected")
        st.subheader("Preferred skills not found")
        st.write(result["missing_preferred"] or "None")

    st.caption(
        "Skill matches use a maintained phrase list. A missing item means the phrase was "
        "not detected in extracted resume text, not that you lack the skill. Job skills "
        "are treated as required unless the description clearly calls them preferred."
    )
    found_skills = result["matched_required"] + result["matched_preferred"]
    if found_skills:
        evidence_rows = [
            {"Detected skill": skill, "Resume text evidence": resume.skill_evidence.get(skill, "Phrase detected")}
            for skill in found_skills
        ]
        st.dataframe(pd.DataFrame(evidence_rows), hide_index=True, use_container_width=True)
    chart_rows = [
        {"Group": "Required", "Status": "Found", "Count": len(result["matched_required"])},
        {"Group": "Required", "Status": "Not found", "Count": len(result["missing_required"])},
        {"Group": "Preferred", "Status": "Found", "Count": len(result["matched_preferred"])},
        {"Group": "Preferred", "Status": "Not found", "Count": len(result["missing_preferred"])},
    ]
    chart = px.bar(pd.DataFrame(chart_rows), x="Group", y="Count", color="Status", barmode="group")
    st.plotly_chart(chart, use_container_width=True)
    return result


def run() -> None:
    st.title("AI Resume Analyzer")
    st.caption("An educational prototype for exploring resume text and job-description skills.")
    page = st.sidebar.selectbox("Menu", ["Analyze", "About and privacy"])

    if page == "About and privacy":
        st.header("About this prototype")
        st.write(
            "This project demonstrates PDF text extraction, phrase-based skill comparison, "
            "and experimental classifiers trained on synthetic examples. It is not a hiring "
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
    except Exception:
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

    try:
        prediction = predict_resume(resume.text, get_models())
    except ModelLoadError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("The experimental classifiers could not analyze this resume.")
        return

    with st.expander("Experimental model predictions", expanded=False):
        st.warning(
            "These classifiers were trained on synthetic template data. Their labels are "
            "experimental and should not guide hiring or career decisions."
        )
        role_col, experience_col = st.columns(2)
        role_col.metric("Predicted job-role category", str(prediction["role"]))
        experience_col.metric("Predicted experience category", str(prediction["experience"]))

    analysis_result: dict[str, object] = {
        "predicted_role": prediction["role"],
        "predicted_experience": prediction["experience"],
        "resume_skills": resume.skills,
    }
    if job_description.strip():
        st.subheader("Job-description comparison")
        overlap = text_overlap_score(resume.text, job_description)
        st.metric("Text-overlap indicator", f"{overlap:.2f}%")
        st.caption(
            "This is TF-IDF wording overlap, not a qualification, ATS, or hiring score. "
            "Different phrasing can change the result."
        )
        skill_result = render_skill_analysis(resume, job_description)
        analysis_result.update(
            text_overlap_indicator=overlap,
            required_skills_found=skill_result["matched_required"],
            required_skills_not_found=skill_result["missing_required"],
            preferred_skills_found=skill_result["matched_preferred"],
            preferred_skills_not_found=skill_result["missing_preferred"],
            required_skill_coverage=skill_result["required_coverage"],
            preferred_skill_coverage=skill_result["preferred_coverage"],
        )

    csv_bytes = pd.DataFrame([analysis_result]).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download this analysis as CSV",
        data=csv_bytes,
        file_name="resume_analysis.csv",
        mime="text/csv",
    )

    recommendations = {
        "Data Science": ds_course,
        "Web Development": web_course,
        "Android Development": android_course,
        "IOS Development": ios_course,
        "UI-UX": uiux_course,
    }
    courses = recommendations.get(str(prediction["role"]), [])
    if courses:
        st.subheader("Learning resources")
        for title, url in courses:
            st.markdown(f"- [{title}]({url})")


run()
