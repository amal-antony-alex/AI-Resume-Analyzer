# Streamlit Community Cloud deployment review

Reviewed on January 1, 2027. Recheck the linked policies before any public launch because provider practices can change.

## Confirmed from Streamlit's documentation

- Community Cloud runs the app on provider-managed infrastructure. Streamlit describes app deletion as deleting app source and files copied or created in the app environment, while retaining an application-coordinate record until account deletion.
- Community Cloud's sharing controls can make an app public or private. Public apps can be indexed by search engines.
- Files generated while an app runs are not guaranteed to persist across sessions.
- Streamlit directs users to Snowflake's Privacy Notice for its privacy policy.

Sources

- [Streamlit Community Cloud trust and security](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/trust-and-security)
- [Sharing a Community Cloud app](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
- [Search indexability of public apps](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app/indexability)
- [Streamlit privacy policy](https://streamlit.io/privacy-policy)

## What remains unverified

The public documentation reviewed here does not state a specific retention period for uploaded resume bytes, extracted text, session state, application logs, or backups. The app avoids intentionally persisting resume files and results in its own code, but that does not establish the hosting provider's retention behavior.

Before asking people to upload real resumes, review the current Snowflake Privacy Notice and Community Cloud terms, confirm upload/session/log retention with the provider if necessary, and decide whether the public app should be private. Do not describe the service as providing a specific deletion guarantee until those details are verified.

For a real-resume pilot, use a private test app if account settings allow it. Public Community Cloud apps can be indexed by search engines. Confirm the deployed app's actual sharing setting in the owner workspace before inviting participants.
