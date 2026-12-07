# RAG Implementation

A minimal local RAG (Retrieval-Augmented Generation) service built with Spring Boot, Spring AI, Ollama and pgvector. You upload a text document and then ask questions about it: the app finds the relevant paragraphs and the LLM answers using only them.

```mermaid
flowchart LR
    subgraph Upload
        Doc["TXT document"] --> Split["Split into paragraphs<br/>(sliding window)"]
        Split --> Embed1["Embedding model"]
        Embed1 --> DB[("pgvector")]
    end
    subgraph Ask
        Q["Question"] --> Embed2["Embedding model"]
        Embed2 --> DB
        DB --> Ctx["Relevant paragraphs"]
        Ctx --> Prompt["Prompt"]
        Q --> Prompt
        Prompt --> LLM["LLM (Ollama)"]
        LLM --> A["Answer"]
    end
```

## How it works

`ParagraphTextReader` splits a document into overlapping chunks of 5 paragraphs, and Spring AI stores their embeddings in PostgreSQL with the pgvector extension. When a question comes in, `DocumentService` runs a similarity search, merges neighbouring chunks back into whole passages and sends them to the chat model with the instruction to answer only from that content. Everything runs locally, with no external API calls.

## Quick start

```sh
ollama pull qwen:7b
ollama pull mofanke/dmeta-embedding-zh
docker run --name pgvector -e POSTGRES_PASSWORD=postgres -p 5432:5432 -d pgvector/pgvector:pg16
mvn spring-boot:run
```

Set `spring.datasource.url` in `src/main/resources/application.yml` to your PostgreSQL address first.

| Endpoint | Description |
|---|---|
| `POST /api/vi/rag/upload` | Upload a `.txt` file (form field `file`) |
| `GET /api/vi/rag/search?keyword=...` | Find relevant passages |
| `GET /api/vi/rag/chat?message=...` | Ask a question about the uploaded documents |

Based on [jianyuan1991/ragdemo](https://github.com/jianyuan1991/ragdemo), MIT.
