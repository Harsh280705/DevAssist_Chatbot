# DevAssist Chatbot

Programming-only AI assistant with RAG, WebSocket streaming, and Nginx reverse proxy.

## Stack
- Frontend: Vue 3 + Vite + TailwindCSS
- Backend: FastAPI + Uvicorn (Python 3.11)
- AI: Groq Cloud API (default model `openai/gpt-oss-120b`)
- RAG: sentence-transformers/all-MiniLM-L6-v2 + FAISS (persisted locally)
- Proxy: Nginx

## SRS model note
The SRS references Llama 3 70B / Mixtral 8x7B. Those identifiers are deprecated/enterprise-only on Groq's current tiers, so the default is `openai/gpt-oss-120b`. Override via `GROQ_MODEL` in `.env`.

## Prerequisites
- Python 3.11+
- Node.js 18+
- Nginx (Windows binary) for reverse-proxy testing

## Backend setup
```bash
cd backend
python -m venv venv
venv\Scripts\pip install -r requirements.txt
copy ..\.env.example .env
# edit .env and set GROQ_API_KEY
venv\Scripts\uvicorn main:app --host 127.0.0.1 --port 8000
```

## Frontend dev
```bash
cd frontend
npm install
npm run dev
```
Dev server: http://localhost:5173 (proxies to backend at :8000 via VITE_API_BASE).

## Production build
```bash
cd frontend
npm run build
```
Output: `frontend/dist`.

## Nginx (Windows)
1. Download nginx for Windows and extract (e.g. `C:\nginx`).
2. Copy project `nginx.conf` to `C:\nginx\conf\nginx.conf` (back up original).
3. Ensure `frontend/dist` is built.
4. Test config: `nginx.exe -t`
5. Start: `start nginx` (or `nginx.exe`).
6. Open http://localhost:8080
7. Reload: `nginx.exe -s reload`
8. Stop: `nginx.exe -s quit`

Notes:
- `client_max_body_size 6m` allows 5 MB uploads.
- `/ws/chat` is proxied with WebSocket upgrade headers.
- Frontend SPA fallback enabled.

## Testing
Backend:
```bash
cd backend
venv\Scripts\pytest -q
```
Tests cover startup, uploads (pdf/txt/md), validation, size limit, chunking, embeddings, FAISS, retrieval, WebSocket streaming/disconnect, rate-limit handling.
SQLite conversation/document metadata is stored in `backend/devassist.sqlite3`; uploaded files are stored in `backend/uploads/`, and FAISS data is stored in `backend/faiss.index` with metadata in `backend/faiss_meta.json`. Existing `conversations.json` and `documents.json` files are imported without being deleted.

Frontend:
```bash
cd frontend
npm run build
```
Manual UI checks: chat, streaming, markdown, highlighting, copy, upload, errors, responsive.

## API
- `GET /health`
- `POST /upload` (multipart/form-data, field `file`)
- `GET /documents`
- `WS /ws/chat` (send `{"message": "..."}`, receive `{"token":..., "status":"streaming"}` then `{"status":"done"}`)

## Persistence
- Conversations, ordered messages, titles, pin state, and uploaded-document metadata are stored in SQLite.
- Uploaded files and the FAISS index are kept under `backend/`; indexes are restored at startup and rebuilt from saved files when needed.
- The frontend reloads conversation history and the uploaded-document list from the backend when opened.

## Limitations
- Groq requires a valid API key; tests that need it are skipped/not run without credentials.
- Nginx must be installed separately (not bundled).
