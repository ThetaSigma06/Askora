# Deployment Guide

## Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, select **Create app** and choose the repository, branch, and `app.py` entry point.
3. In **Advanced settings → Secrets**, add:

   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   CHAT_MODEL = "gemini-3.5-flash-lite"
   EMBEDDING_MODEL = "gemini-embedding-001"
   ```

4. Deploy. The app reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and optional model overrides from environment variables or Streamlit secrets.

### Caveat

Community Cloud storage may be ephemeral. Do not store confidential data or rely on local Chroma/CSV persistence for production workloads.

## Docker deployment

```bash
docker build -t askora .
docker run --rm \
  --name askora \
  --env-file .env \
  --publish 8501:8501 \
  --volume "$(pwd)/storage:/app/storage" \
  askora
```

The container runs as a non-root user and exposes a healthcheck at `/_stcore/health`. Mount `/app/storage` to persist ChromaDB collections and saved Ragas CSV reports across container restarts.
