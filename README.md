# SPS AI Assistant

**An experimental AI assistant for pipeline simulation and flow assurance, built with FastAPI, OpenAI, and retrieval-augmented generation (RAG).**

SPS AI Assistant is a domain-focused engineering chatbot prototype. It combines conversational AI with a searchable PDF knowledge base so engineers can ask questions about pipeline simulation, flow assurance, operating procedures, and technical manuals.

The project demonstrates a practical RAG workflow: ingest PDF manuals, split documents into chunks, generate embeddings, retrieve relevant passages using FAISS, and provide the retrieved context to an OpenAI model. Responses can include source file and page metadata.

> **Project status:** Experimental portfolio project / starter implementation. It is not a validated engineering tool, a production-ready service, or a substitute for approved engineering procedures and professional review. Verify all technical recommendations independently.

## What it includes

- **FastAPI backend** for chat, conversation history, health checks, and an embeddable chat interface.
- **OpenAI-powered responses** using the Chat Completions API.
- **PDF knowledge ingestion** with LangChain's PDF loader and recursive text splitting.
- **Vector search** using OpenAI embeddings and a local FAISS index.
- **Multi-query retrieval** that expands a question into alternative searches, retrieves candidate passages, and removes duplicate chunks.
- **Source metadata** including the originating PDF filename and page number.
- **Conversation persistence** with SQLModel and SQLite by default, with PostgreSQL support through DATABASE_URL.
- **Browser chat UI** served from /chat-ui.

## Architecture

~~~text
PDF manuals
    |
    v
PDF loader -> text chunks -> OpenAI embeddings
                                |
                                v
                         FAISS vector index
                                |
User question -> query expansion -> similarity search
                                      |
                                      v
                              Retrieved passages
                                      |
                                      v
                             OpenAI chat model
                                      |
                                      v
                         Answer + source metadata

FastAPI <-> SQLModel <-> SQLite / PostgreSQL
   |
   +--> Embedded chat interface
~~~

## Technology

- Python 3.11+
- FastAPI and Uvicorn
- OpenAI Python SDK and OpenAI embeddings
- LangChain document loaders, text splitters, and FAISS integration
- FAISS CPU
- SQLModel with SQLite or PostgreSQL
- Pydantic
- HTML, CSS, and JavaScript chat interface

## Getting started

### Prerequisites

- Python 3.11 or newer
- An OpenAI API key
- Optional: PostgreSQL database
- PDF manuals that you are authorized to process

### 1. Clone the project

~~~bash
git clone https://github.com/epicmaxo/sps-ai-.git
cd sps-ai-
~~~

### 2. Create a virtual environment

~~~bash
python -m venv .venv
~~~

Activate it:

~~~bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
~~~

### 3. Install dependencies

~~~bash
pip install -r requirements.txt
~~~

### 4. Configure environment variables

~~~bash
cp .env.example .env
~~~

On Windows, create the .env file manually if cp is unavailable.

Set at least:

| Variable | Required | Description |
| --- | --- | --- |
| OPENAI_API_KEY | Yes, for AI chat and ingestion | OpenAI API key |
| DATABASE_URL | No | Database connection string; defaults to local SQLite |
| PORT | No | Deployment platforms commonly provide this automatically |

Example PostgreSQL URL:

~~~env
DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/DATABASE
~~~

Never commit your real .env file, API keys, database credentials, or private documents.

### 5. Add documents to the knowledge folder

Create a knowledge/ directory and place authorized PDF manuals inside it:

~~~text
knowledge/
  your-authorized-manual.pdf
~~~

### 6. Build the vector index

Run:

~~~bash
python ingest.py
~~~

The ingestion script reads PDFs from knowledge/, extracts pages, splits the text into overlapping chunks, creates OpenAI embeddings, and saves a local FAISS index in faiss_index/.

Re-run ingestion whenever you change the source documents. The current script rebuilds the local index rather than incrementally updating it.

### 7. Start the API

~~~bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
~~~

Useful local URLs:

- Health check: http://127.0.0.1:8000/health/
- Chat interface: http://127.0.0.1:8000/chat-ui
- Interactive API docs: http://127.0.0.1:8000/docs

The API can start without an OpenAI key, but chat and embedding operations require a valid key.

## API overview

### Health check

~~~http
GET /health/
~~~

### Send a chat message

~~~http
POST /api/chat/
Content-Type: application/json

{
  "message": "What factors can contribute to pressure drop in a pipeline?"
}
~~~

Continue an existing conversation by including its ID:

~~~json
{
  "message": "How would elevation affect that analysis?",
  "conversation_id": "YOUR_CONVERSATION_ID"
}
~~~

The response includes a conversation ID, message ID, generated answer, and retrieved source metadata.

### Conversation endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/conversations/ | List conversations |
| GET | /api/conversations/{conversation_id}/ | Get conversation metadata |
| GET | /api/conversations/{conversation_id}/messages/ | Get conversation messages |
| GET | /api/suggestions/{model_id}/ | Suggestions placeholder |
| POST | /api/suggestions/{model_id}/analyze/ | Suggestions placeholder |

## Deployment

A Render configuration is included in render.yaml. The service uses:

~~~bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port $PORT
~~~

Configure OPENAI_API_KEY and, if using PostgreSQL, DATABASE_URL in the deployment environment. The FAISS index is stored on the local filesystem; ensure your deployment provides persistent storage or a repeatable indexing step if the service needs the index after redeployments.

## Important security and engineering limitations

This repository is an early-stage prototype. Before exposing it to real users or deploying it for operational use, address at least the following:

- **No user authentication or authorization is implemented on the chat and conversation endpoints.** Conversation records are not scoped to an authenticated user.
- **CORS currently allows all origins.** Restrict origins to trusted application domains before deployment.
- **FAISS loading enables dangerous deserialization.** Only load index files that you created and trust; never load an index supplied by an untrusted party.
- **The current RAG retrieval and prompting are experimental.** Evaluate retrieval quality, grounding, citation accuracy, and failure behavior against a representative test set.
- **Engineering outputs are not validated.** Do not use generated answers as the sole basis for design, safety, maintenance, or operational decisions.
- Add request limits, rate limits, observability, structured error handling, and appropriate data-retention controls before production use.

## Repository layout

~~~text
.
├── main.py                  # FastAPI app and chat/conversation endpoints
├── database.py              # SQLModel models and database session
├── ingest.py                # PDF ingestion and FAISS index creation
├── test_rag.py              # Manual retrieval smoke test
├── requirements.txt         # Python dependencies
├── render.yaml              # Render deployment configuration
├── Procfile                 # Process start command
├── templates/
│   └── chat_iframe.html     # Browser-based chat interface
├── knowledge/               # Add authorized PDF files here (not for secrets)
└── faiss_index/             # Generated local vector index
~~~

## Contributing

Issues and pull requests are welcome. Useful contributions include:

- Automated tests for ingestion, retrieval, and API endpoints
- Better retrieval ranking and evaluation
- User authentication and conversation ownership
- Configurable model and embedding settings
- Safer index persistence and deployment workflows
- Improved source attribution and engineering-domain evaluation

## License

No license has been specified in this repository yet. Until a license is added, assume the code is not granted an open-source reuse license.
