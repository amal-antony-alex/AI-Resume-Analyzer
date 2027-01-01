# Streamlit Community Cloud deployment review

Reviewed on January 1, 2027. Recheck the linked policies before any public launch because provider practices can change.

## Confirmed from Streamlit's documentation

- Community Cloud runs the app on provider-managed infrastructure. Streamlit describes app deletion as deleting app source and files copied or created in the app environment, while retaining an application-coordinate record until account deletion.
- Community Cloud's sharing controls can make an app public or private. Public apps can be indexed by search engines.
- Invited viewers are identified by email in analytics. The sharing documentation says viewers can also receive analytics access for public apps in the workspace, so inviting study participants has a broader visibility consequence than access to one app alone.
- Files generated while an app runs are not guaranteed to persist across sessions.
- Streamlit directs users to Snowflake's Privacy Notice for its privacy policy.
- Streamlit's Terms of Use state that users must be at least 18 to use Streamlit Services. They also say that Community Cloud processing of personal information is limited to personal, non-commercial purposes and that sensitive personal information must not be processed there.
- The Terms define User Content broadly and grant Snowflake a broad license to use User Content made available through Streamlit Services. The Community Cloud Content Addendum separately addresses content submitted by app owners.
- The Terms page identifies November 2025 as its last update. The linked Snowflake Privacy Notice identifies July 1, 2026 as its last update.

Sources

- [Streamlit Community Cloud trust and security](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/trust-and-security)
- [Sharing a Community Cloud app](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
- [Search indexability of public apps](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app/indexability)
- [Streamlit privacy policy](https://streamlit.io/privacy-policy)
- [Streamlit Terms of Use and Community Cloud Content Addendum](https://streamlit.io/terms-of-use)
- [Snowflake Privacy Notice](https://www.snowflake.com/en/legal/privacy/privacy-policy/)

## What remains unverified

The app now has a clear action that resets the current input widgets and analysis in its Streamlit session. This is an app-level reset, not a provider-side deletion guarantee. The public documentation reviewed here does not state a specific retention period for uploaded resume bytes, extracted text, session state, application logs, or backups. The Snowflake Privacy Notice describes retention based on ongoing business need and notes backup archives as a possible exception, but does not give a fixed duration for these app uploads.

The Terms' broad User Content definition and license make it important to clarify how visitor-uploaded PDFs are treated. The reviewed terms do not clearly explain whether transient resume uploads submitted to this app are covered by those provisions in this exact architecture. This review is not legal advice and does not resolve that question.

Before asking people to upload real resumes, review the current Snowflake Privacy Notice and Community Cloud terms, confirm upload/session/log retention and the scope of the User Content terms with the provider if necessary, and decide whether the app should be private. Do not describe the service as providing a specific deletion guarantee until those details are verified. Do not use Community Cloud to process sensitive personal information. The terms limit personal-information processing to personal, non-commercial use, so confirm this educational pilot fits the current terms before proceeding.

For a real-resume pilot, use a private test app if account settings allow it. Public Community Cloud apps can be indexed by search engines. Confirm the deployed app's actual sharing setting in the owner workspace before inviting participants. Keep hosted study participants 18 or older, consistent with the current Terms of Use. A local-only study still needs participant consent and appropriate data handling.
