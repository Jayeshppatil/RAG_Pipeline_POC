# RAG Tutorial: Gemini + Qdrant (.NET)

A minimal, fully-working Retrieval-Augmented Generation pipeline, built to teach the concepts step by step. Every step from the Microsoft.Learn RAG lesson is here — retrieval, augmentation, generation, and chunking — implemented against **Qdrant** (running locally) and **Gemini** (chat + embeddings), using packages verified current as of this writing.

> Companion project to [MyAiChatbot](#) — a Gemini + Qdrant chatbot with long-term conversational memory. This repo focuses specifically on grounding answers in a static knowledge base rather than remembering past conversations.

## Why this differs from the Microsoft doc

The Microsoft.Learn lesson shows the newer `Microsoft.Extensions.VectorData` abstraction (`[VectorStoreKey]`, `[VectorStoreVector]`, `collection.SearchAsync(...)`) via `Microsoft.SemanticKernel.Connectors.Qdrant`. That connector package is **still marked `-preview`**, and its method names have already shifted between different versions of Microsoft's own examples (`EnsureCollectionExistsAsync` in one place, `CreateCollectionIfNotExistsAsync` in another). To keep this tutorial reliable, we use `QdrantClient` directly — the same lower-level, stable API your existing chatbot project already uses. The RAG *concepts* are identical either way; only the vector-store plumbing differs.

## Packages (verified versions)

| Package | Version | Role |
|---|---|---|
| `Mscc.GenerativeAI.Microsoft` | 3.1.0 | Gemini implementation of `IChatClient` / `IEmbeddingGenerator` |
| `Qdrant.Client` | 1.18.1 | Vector database client |

## Setup

```bash
export GOOGLE_API_KEY="your-key-here"   # from https://aistudio.google.com/apikey
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant   # if you don't already have Qdrant running
dotnet restore
dotnet run
```

The first run seeds a small knowledge base (refund policy, warranty, account recovery, shipping policy) into Qdrant. Subsequent runs skip seeding since the collection is no longer empty.

## The RAG pipeline, concept by concept

### 1. Indexing (offline, done once per document)
`ChunkText` → `EmbedAsync` → `qdrant.UpsertAsync`

Large documents are split into overlapping word-count chunks (`ChunkText`) before embedding. Two reasons:
- Embedding models lose precision on very long text.
- Smaller chunks retrieve more precisely — you get the exact paragraph that answers the question, not a whole document that's 90% irrelevant.

The overlap (20 words by default) means a sentence sitting on a chunk boundary still has full context in at least one chunk.

### 2. Retrieval (`RetrieveAsync`)
The user's question is embedded with the *same* embedding model used for indexing, then Qdrant returns the `TopK` closest chunks by cosine similarity. This is a semantic search, not keyword matching — it finds meaning, not exact words.

### 3. Augmentation (`BuildAugmentedPrompt`)
This is the step that actually makes RAG work: the retrieved chunks are inserted into the prompt with an explicit instruction to answer *only* from that context, and to say so plainly if the answer isn't there. Without this instruction, the model will happily fall back on its own (possibly outdated, possibly wrong) training knowledge instead of your data.

### 4. Generation (`AskAsync`)
The augmented prompt goes to Gemini like any normal chat call — RAG doesn't change how you call the model, only what you put in the prompt beforehand.

## A note on embedding dimensions

`gemini-embedding-001` outputs 3072-dimensional vectors by default. This project truncates to 768 dimensions (via `EmbeddingGenerationOptions.Dimensions`) to keep the Qdrant index smaller and faster — a reasonable trade-off for a learning project. Truncated Gemini embeddings are **not auto-normalized**, so `EmbedAsync` manually L2-normalizes every vector; skipping this step silently degrades cosine-similarity search quality.

## Things to try next

- Swap `TopK` from 3 to 1 or 5 and see how answer quality/noise changes.
- Ask a question with no matching document (e.g. "What's your pricing for enterprise plans?") and confirm the model says it doesn't know, instead of guessing.
- Add a **category filter** to `RetrieveAsync` using Qdrant's `Filter` API, so retrieval only searches within, say, `"Policies"`.
- Swap chat/embedding models for local Ollama models (`OllamaSharp`) to run the whole pipeline offline — same `IChatClient`/`IEmbeddingGenerator` interfaces, no code changes needed beyond the client setup.
