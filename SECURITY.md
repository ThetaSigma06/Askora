# Security Notes

## Current security model

This repository is designed as a clean, modular RAG application suitable for local use, demos, and portfolio evaluation. Deploying it with confidential enterprise data requires additional organizational controls (SSO, RBAC, audit logging, approved endpoints).

## Safeguards included

- `.env`, Streamlit secrets, local Chroma storage, and evaluation CSV outputs (`storage/`) are excluded from Git.
- Uploaded file types and sizes are validated before ingestion.
- Encrypted PDFs and image-only PDFs with no extractable text are rejected with explicit guidance.
- SHA-256 deduplication skips identical uploads; filename-based replacement removes outdated chunks.
- Retrieved untrusted document excerpts are wrapped in `<context>` tags inside `HumanMessage` rather than interpolated into `SystemMessage`, mitigating indirect prompt injection.
- Citation labels, metadata, and excerpts are HTML-escaped before rendering in Streamlit.
- Random browser-session workspace IDs isolate Chroma collections and chat histories between sessions.
- The Docker container runs as a non-root user (`appuser`) and includes a healthcheck.

## Important limitations

- Random session workspace IDs are not authentication or access control.
- Uploaded content and questions are sent to the Google Gemini API (`GEMINI_API_KEY` / `GOOGLE_API_KEY`). Review provider terms and data-handling policies before uploading sensitive data.
- Local Chroma storage and saved evaluation CSVs sit on the host filesystem.

## Production deployment checklist

- [ ] Add SSO/OAuth and role-based access control.
- [ ] Attach tenant and ACL metadata to chunks and enforce metadata filtering at query time.
- [ ] Manage API keys via a secret manager, never in code or client inputs.
- [ ] Route traffic through an approved enterprise Gemini / Vertex AI endpoint.
- [ ] Replace local Chroma storage with a managed vector database and object storage.
- [ ] Add malware scanning, rate limiting, audit logging, and human review for high-risk workflows.
