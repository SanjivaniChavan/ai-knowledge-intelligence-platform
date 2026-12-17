
# AI Knowledge Intelligence Platform

An AI-powered knowledge intelligence platform designed for Retrieval-Augmented Generation (RAG), semantic search, persistent conversational memory, and agentic document intelligence using locally hosted language models.

The platform aims to transform unstructured documents into searchable knowledge and enable context-aware, evidence-grounded AI interactions through a modular backend architecture.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker&logoColor=white)
![pgvector](https://img.shields.io/badge/pgvector-Vector_Database-336791)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black)
![Status](https://img.shields.io/badge/Status-Active_Development-orange)
![Tests](https://img.shields.io/badge/Tests-10_Passed-brightgreen)

---

## 1. Project Overview

Organizations generate large volumes of unstructured information across technical documentation, research papers, operational manuals, and internal knowledge repositories.

Traditional keyword-based search systems often struggle to understand contextual relationships and semantic meaning.

The AI Knowledge Intelligence Platform is designed to address these challenges through document processing, vector-based retrieval, local language models, and intelligent conversational workflows.

The project emphasizes:

- Modular and maintainable backend architecture.
- Privacy-focused, locally hosted AI processing.
- Reliable document ingestion and validation.
- Persistent knowledge and conversation storage.
- Semantic information retrieval.
- Evidence-grounded AI response generation.
- Automated testing and reproducible development environments.

---

## 2. Key Features

### Implemented Features

- RESTful backend services using FastAPI.
- Interactive Swagger UI and OpenAPI documentation.
- Environment-based application configuration.
- Centralized application logging.
- Dockerized PostgreSQL database with pgvector support.
- SQLAlchemy ORM-based database models.
- Version-controlled database migrations using Alembic.
- Document upload and file validation.
- PDF, DOCX, and TXT document processing.
- Unique file naming and local document storage.
- Document metadata persistence in PostgreSQL.
- Configurable overlapping text chunking.
- Page-level metadata preservation for future citations.
- Exception handling and failed-file cleanup.
- Automated backend and document processing tests.

### Planned Features

- Local embedding generation using Sentence Transformers.
- Vector embedding persistence using pgvector.
- Semantic similarity search.
- Retrieval-Augmented Generation pipeline.
- Source citations and evidence-grounded responses.
- Local LLM integration using Ollama.
- Persistent conversational memory.
- Agentic workflows using LangChain and LangGraph.
- Hybrid retrieval and document reranking.
- RAG evaluation and performance monitoring.
- Interactive frontend application.

---

## 3. System Architecture

### Target Architecture

```mermaid
flowchart TD
    A[User Interface] --> B[FastAPI Backend]
    B --> C[Document Ingestion API]
    B --> D[Query and Chat API]

    C --> E[File Validation and Storage]
    E --> F[Document Text Extraction]
    F --> G[Text Chunking]
    G --> H[Sentence Transformers]
    H --> I[(PostgreSQL and pgvector)]

    D --> J[Query Embedding]
    J --> K[Semantic Retrieval]
    I --> K

    K --> L[Context Construction]
    L --> M[Agentic Workflow]
    M --> N[Ollama Local LLM]
    N --> O[Grounded Response]
    O --> A

    D --> P[Conversation Memory]
    P --> I

    O --> Q[Evaluation and Monitoring]
```

The backend foundation, document ingestion, database schema, and standalone text chunking module are currently implemented. Embedding generation, retrieval, and AI orchestration are under development.

---

## 4. Technology Stack

| Category | Technologies | Status |
|----------|-------------|--------|
| Programming Language | Python 3.12 | Implemented |
| Backend Framework | FastAPI | Implemented |
| API Documentation | Swagger UI, OpenAPI | Implemented |
| Database | PostgreSQL 16 | Implemented |
| Vector Database | pgvector | Configured |
| ORM | SQLAlchemy | Implemented |
| Database Migration | Alembic | Implemented |
| Data Validation | Pydantic | Implemented |
| Document Processing | pypdf, python-docx | Implemented |
| File Handling | aiofiles, python-multipart | Implemented |
| Text Chunking | Custom Python implementation | Implemented |
| Embedding Model | all-MiniLM-L6-v2 | Planned |
| Embedding Framework | Sentence Transformers | Planned |
| Local LLM | Qwen 2.5 3B via Ollama | Planned integration |
| AI Orchestration | LangChain, LangGraph | Planned |
| Containerization | Docker, Docker Compose | Implemented |
| Testing | Pytest | Implemented |
| Version Control | Git, GitHub | Implemented |

---

## 5. Project Structure

```text
ai-knowledge-intelligence-platform/
│
├── .github/
│
├── alembic/
│   ├── versions/
│   ├── env.py
│   └── script.py.mako
│
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   ├── api/
│   │   │   └── documents.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── logging.py
│   │   ├── db/
│   │   │   └── database.py
│   │   ├── evaluation/
│   │   ├── memory/
│   │   ├── models/
│   │   │   ├── conversation.py
│   │   │   ├── document.py
│   │   │   ├── document_chunk.py
│   │   │   └── message.py
│   │   ├── rag/
│   │   │   └── chunking.py
│   │   ├── repositories/
│   │   │   └── document_repository.py
│   │   ├── schemas/
│   │   ├── services/
│   │   │   ├── document_service.py
│   │   │   └── file_service.py
│   │   ├── workers/
│   │   └── main.py
│   │
│   └── tests/
│       ├── test_main.py
│       └── test_document_service.py
│
├── datasets/
├── docs/
├── frontend/
├── screenshots/
├── storage/
│   └── uploads/
│
├── .env.example
├── .gitignore
├── alembic.ini
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Some directories are reserved for upcoming modules. Local storage directories are excluded from version control and may need to be created during setup.

---

## 6. Document Processing Pipeline

### Current Workflow

```mermaid
flowchart LR
    A[Upload Document] --> B[Validate File]
    B --> C[Generate Unique Filename]
    C --> D[Save File]
    D --> E[Extract Text]
    E --> F[Clean and Validate Content]
    F --> G[Register Document in PostgreSQL]
    G --> H[Return Processing Metadata]
```

The document ingestion service currently supports:

| File Format | Processing Library |
|-------------|-------------------|
| PDF | pypdf |
| DOCX | python-docx |
| TXT | Python native file handling |

Uploaded documents are validated, assigned unique storage filenames, processed for readable text, and registered in PostgreSQL.

The text chunking module is implemented independently and will be integrated into the embedding pipeline.

Scanned PDFs requiring OCR are not currently supported.

---

## 7. Text Chunking Strategy

The platform implements configurable word-based overlapping chunking to preserve contextual continuity between document segments.

### Default Configuration

| Parameter | Value |
|-----------|-------|
| Chunk size | 150 words |
| Chunk overlap | 30 words |
| Chunking method | Sliding window |
| Chunk indexing | Sequential |
| Page metadata | Preserved when available |
| Target embedding dimension | 384 |

The chunking module provides:

- Configurable chunk size and overlap.
- Sequential chunk indexing.
- Page-level metadata preservation.
- Empty content handling.
- Configuration validation.
- Application logging.

Token-aware and semantic chunking may be introduced in future versions to improve retrieval quality.

---

## 8. Database Design

The platform uses PostgreSQL as its primary relational and vector-enabled database.

```mermaid
erDiagram
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : contains
    CONVERSATIONS ||--o{ MESSAGES : contains

    DOCUMENTS {
        UUID id PK
        VARCHAR filename
        VARCHAR file_type
        BIGINT file_size
        VARCHAR file_path
        VARCHAR status
        TIMESTAMP created_at
        TIMESTAMP updated_at
    }

    DOCUMENT_CHUNKS {
        UUID id PK
        UUID document_id FK
        INTEGER chunk_index
        TEXT content
        INTEGER page_number
        VECTOR embedding
        TIMESTAMP created_at
    }

    CONVERSATIONS {
        UUID id PK
        VARCHAR title
        TEXT summary
        TIMESTAMP created_at
        TIMESTAMP updated_at
    }

    MESSAGES {
        UUID id PK
        UUID conversation_id FK
        VARCHAR role
        TEXT content
        JSONB sources
        VARCHAR model_name
        TIMESTAMP created_at
    }
```

### Database Capabilities

- UUID-based primary keys.
- Foreign key relationships.
- Cascading deletion.
- Unique document chunk constraints.
- Indexed foreign key columns.
- JSONB-based source metadata.
- Support for 384-dimensional vector embeddings.
- Version-controlled schema migrations.

The database schema is prepared for document embeddings and persistent conversational memory. Currently, document metadata persistence is implemented and verified.

---

## 9. API Documentation

The platform exposes RESTful APIs through FastAPI.

### Available Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Application information |
| GET | `/api/v1/health` | Application health check |
| POST | `/api/v1/documents/upload` | Upload, validate, extract, and register a document |

### Planned Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/documents` | List registered documents |
| GET | `/api/v1/documents/{id}` | Retrieve document details |
| DELETE | `/api/v1/documents/{id}` | Delete a document |
| POST | `/api/v1/search` | Perform semantic search |
| POST | `/api/v1/chat` | Generate grounded AI responses |
| GET | `/api/v1/conversations` | Retrieve conversations |
| GET | `/api/v1/conversations/{id}` | Retrieve conversation history |

### Interactive Documentation

Once the application is running:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- OpenAPI Schema: http://127.0.0.1:8000/openapi.json

---

## 10. Installation and Local Setup

### Prerequisites

- Python 3.12
- Git
- Docker Desktop or Docker Engine with Docker Compose
- Ollama for upcoming local LLM functionality

### Step 1: Clone the Repository

```bash
git clone https://github.com/SanjivaniChavan/ai-knowledge-intelligence-platform.git

cd ai-knowledge-intelligence-platform
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

Update `.env` with your local configuration.

```env
APP_NAME="AI Knowledge Intelligence Platform"
APP_VERSION=0.1.0
APP_ENV=development

API_PREFIX=/api/v1

POSTGRES_HOST=127.0.0.1
POSTGRES_PORT=5433
POSTGRES_DB=knowledge_db
POSTGRES_USER=knowledge_user
POSTGRES_PASSWORD=your_local_password

OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=qwen2.5:3b
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

Ensure that the PostgreSQL credentials match the Docker Compose configuration.

Never commit the actual `.env` file or database credentials.

### Step 5: Start PostgreSQL

```bash
docker compose up -d
```

Verify the container status:

```bash
docker compose ps
```

### Step 6: Enable pgvector

```bash
docker exec -it knowledge-postgres psql -U knowledge_user -d knowledge_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### Step 7: Apply Database Migrations

```bash
alembic upgrade head
```

Verify the migration:

```bash
alembic current
```

### Step 8: Create Local Upload Storage

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path storage/uploads
```

Linux or macOS:

```bash
mkdir -p storage/uploads
```

### Step 9: Start the Backend

```bash
python -m uvicorn backend.app.main:app --reload
```

Open the application documentation:

```text
http://127.0.0.1:8000/docs
```

### Optional: Prepare the Local LLM

For upcoming AI functionality, install Ollama and download the configured model:

```bash
ollama pull qwen2.5:3b
```

```bash
ollama list
```

Ollama is not required for the currently implemented document ingestion endpoints.

---

## 11. Example API Usage

### Upload a Document

```bash
curl -X POST \
  "http://127.0.0.1:8000/api/v1/documents/upload" \
  -H "accept: application/json" \
  -F "file=@sample.txt"
```

For Windows PowerShell:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/documents/upload" -F "file=@sample.txt"
```

### Example Response

HTTP Status: `201 Created`

```json
{
  "message": "Document processed successfully",
  "document_id": "6d6b5ece-3b56-484e-8020-6a1d5bd1b6a1",
  "filename": "sample_ai.pdf",
  "stored_filename": "generated-unique-filename.pdf",
  "file_type": "pdf",
  "file_size": 182428,
  "status": "extracted",
  "total_sections": 1,
  "total_characters": 520
}
```

The response values depend on the uploaded document.

---

## 12. Testing and Quality Assurance

The project uses Pytest for automated backend testing.

Run the complete test suite:

```bash
python -m pytest backend/tests -v
```

### Current Test Coverage Areas

- Application root endpoint.
- Application health endpoint.
- Invalid endpoint handling.
- Document text cleaning.
- TXT text extraction.
- DOCX text extraction.
- Empty document handling.
- Unsupported document format handling.
- Missing document handling.
- PDF without readable text handling.

### Latest Verified Test Result

```text
10 passed, 1 warning
```

The remaining warning relates to a Starlette TestClient dependency deprecation.

Additional unit and integration tests will be introduced for chunking, embeddings, database operations, retrieval, and AI-generated responses.

---

## 13. Engineering Practices

The platform follows software engineering practices focused on maintainability and reliability.

- Separation of concerns across API, service, repository, and database layers.
- Modular application architecture.
- Environment-based configuration management.
- Database schema versioning.
- Asynchronous file handling.
- Threadpool-based execution of synchronous document processing.
- Input validation and exception handling.
- Centralized application logging.
- Automated testing.
- Containerized database infrastructure.
- Conventional Git commit messages.
- Local secret and uploaded-file exclusion through `.gitignore`.

The project is currently a development-stage implementation and is not intended for unrestricted production deployment.

---

## 14. Development Roadmap

### Phase 1: Backend Foundation

- [x] Initialize project architecture.
- [x] Configure FastAPI application.
- [x] Implement environment configuration.
- [x] Configure application logging.
- [x] Implement health and root endpoints.
- [x] Establish GitHub repository.

### Phase 2: Database Infrastructure

- [x] Configure Docker Compose.
- [x] Set up PostgreSQL.
- [x] Enable pgvector extension.
- [x] Configure SQLAlchemy.
- [x] Design relational database models.
- [x] Implement Alembic migrations.
- [x] Verify database connectivity.

### Phase 3: Document Intelligence

- [x] Implement document upload API.
- [x] Implement file validation and storage.
- [x] Support PDF, DOCX, and TXT extraction.
- [x] Implement document metadata persistence.
- [x] Implement overlapping text chunking.
- [ ] Add automated chunking tests.
- [ ] Integrate chunking with document ingestion.

### Phase 4: Embeddings and Semantic Retrieval

- [ ] Integrate Sentence Transformers.
- [ ] Generate 384-dimensional embeddings.
- [ ] Persist document chunks and embeddings.
- [ ] Implement vector similarity search.
- [ ] Introduce vector indexing.
- [ ] Implement hybrid retrieval and reranking.

### Phase 5: Retrieval-Augmented Generation

- [ ] Integrate Ollama local LLM.
- [ ] Implement query processing.
- [ ] Build context construction pipeline.
- [ ] Implement grounded response generation.
- [ ] Add document source citations.
- [ ] Handle insufficient retrieval context.

### Phase 6: Memory and Agentic AI

- [ ] Implement conversation persistence.
- [ ] Introduce conversational context management.
- [ ] Implement conversation summarization.
- [ ] Integrate LangChain and LangGraph.
- [ ] Implement conditional agentic workflows.
- [ ] Introduce response validation.

### Phase 7: Evaluation and Frontend

- [ ] Develop retrieval evaluation metrics.
- [ ] Evaluate response relevance and faithfulness.
- [ ] Introduce latency and performance monitoring.
- [ ] Develop interactive frontend.
- [ ] Implement document management interface.
- [ ] Implement conversational AI interface.
- [ ] Add comprehensive integration tests.
- [ ] Configure continuous integration.
- [ ] Complete technical documentation.

---

## 15. Potential Use Cases

- Enterprise knowledge management.
- Technical documentation assistants.
- Research paper analysis.
- Internal policy and procedure search.
- Customer support knowledge assistants.
- Educational document exploration.
- Personal knowledge management.
- Engineering troubleshooting assistants.

These use cases represent the intended capabilities of the completed platform.

---

## 16. Privacy and Security

The platform is designed around local document storage and locally hosted AI models.

Current development safeguards include:

- Environment-based credential management.
- File type and upload validation.
- Unique stored filenames.
- Failed-file cleanup.
- Local database connectivity.
- Exclusion of private uploaded documents from version control.

Future security improvements include authentication, authorization, rate limiting, document-level access control, and additional input validation.

---

## 17. Project Status

**Active Development**

The backend foundation, relational database infrastructure, document ingestion pipeline, and standalone text chunking module are implemented.

The next milestone focuses on local embedding generation, vector persistence, and semantic retrieval.

The project is being developed with an emphasis on reproducibility, maintainability, local AI processing, and practical software engineering.

---

## 18. Author

**Sanjivani Chavan**

Software Engineer | Backend Engineering | Artificial Intelligence & Data Science

GitHub: [SanjivaniChavan](https://github.com/SanjivaniChavan)

---
