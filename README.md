# DevAssist Chatbot

DevAssist is a programming-focused AI chatbot that helps developers understand code, debug problems, and answer technical questions. It uses Retrieval-Augmented Generation (RAG) to provide context-aware answers from uploaded documents.

## Features

- AI-powered programming assistance using Groq.
- Real-time responses through WebSocket streaming.
- Document upload and question answering (PDF, TXT, Markdown).
- RAG using Sentence Transformers and FAISS.
- Persistent chat history and uploaded-document metadata using SQLite.
- Nginx reverse proxy support.

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Vue 3, Vite, TailwindCSS |
| Backend | FastAPI, Python 3.11 |
| AI Model | Groq (`openai/gpt-oss-120b`) |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Database | SQLite |
| Reverse Proxy | Nginx |

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js 18+
- Groq API key

### 1. Clone the Repository

```bash
git clone https://github.com/Harsh280705/DevAssist_Chatbot.git
cd DevAssist_Chatbot
```

### 2. Configure the Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root using `.env.example` and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Start the backend:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

### 3. Start the Frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser.

## Production Build

To build the frontend:

```bash
cd frontend
npm run build
```

The production files are generated in `frontend/dist`.

## License

No license has been specified yet.
