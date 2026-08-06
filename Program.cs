using Microsoft.Extensions.AI;
using Mscc.GenerativeAI.Microsoft;
using Qdrant.Client;
using Qdrant.Client.Grpc;

// =====================================================================================
// RAG (Retrieval-Augmented Generation) — step-by-step tutorial
//
// RAG has exactly two phases:
//   1. RETRIEVAL  — find the pieces of YOUR data that are relevant to the question
//   2. GENERATION — hand those pieces to the LLM as context and let it answer from them
//
// Packages used (verified current as of writing this):
//   Mscc.GenerativeAI.Microsoft 3.1.0   -> Gemini implementation of IChatClient / IEmbeddingGenerator
//   Qdrant.Client 1.18.1                -> low-level Qdrant client (vector database)
// We use QdrantClient directly rather than the newer Microsoft.Extensions.VectorData +
// Microsoft.SemanticKernel.Connectors.Qdrant abstraction, because that connector package
// is still "-preview" and its API has already changed between doc revisions. Fewer moving
// parts = fewer surprises while you're learning the concepts.
// =====================================================================================

// ---- Configuration ----
var GoogleApiKey = Environment.GetEnvironmentVariable("GOOGLE_API_KEY")
    ?? throw new InvalidOperationException("Set the GOOGLE_API_KEY environment variable with your Gemini API key.");
const string ChatModel = "gemini-3.6-flash";        // current stable Gemini chat model
const string EmbeddingModel = "gemini-embedding-001"; // current Gemini embedding model
const string QdrantCollectionName = "rag_knowledge_base";
const int EmbeddingDimensions = 768;   // gemini-embedding-001 defaults to 3072 dims; we truncate for a smaller/faster index
const int TopK = 3;                    // how many chunks to retrieve per question
const int ChunkSizeWords = 120;        // words per chunk when splitting long documents
const int ChunkOverlapWords = 20;      // overlap between consecutive chunks (preserves context across chunk boundaries)

// ---- Set up Gemini clients ----
// Note: use NAMED args (apiKey:, model:) — GeminiChatClient/GeminiEmbeddingGenerator have a
// second constructor overload meant for Vertex AI (projectId, region, accessToken, model) that
// positional args can accidentally match, silently trying to shell out to `gcloud` instead of
// calling the plain API-key endpoint.
IChatClient chatClient = new GeminiChatClient(apiKey: GoogleApiKey, model: ChatModel);
IEmbeddingGenerator<string, Embedding<float>> embeddingGenerator =
    new GeminiEmbeddingGenerator(apiKey: GoogleApiKey, model: EmbeddingModel);

// ---- Set up Qdrant and make sure our knowledge-base collection exists ----
var qdrant = new QdrantClient("localhost", 6334);

if (!await qdrant.CollectionExistsAsync(QdrantCollectionName))
{
    await qdrant.CreateCollectionAsync(
        QdrantCollectionName,
        new VectorParams { Size = EmbeddingDimensions, Distance = Distance.Cosine });
}

Console.WriteLine("RAG Tutorial — Gemini + Qdrant (type 'exit' to quit)");
Console.WriteLine("------------------------------------------------------");

// ---- Step 1: seed the knowledge base (only runs if it's empty) ----
// This is the "indexing" or "ingestion" pipeline: read source content -> chunk it ->
// embed each chunk -> store the (vector, text, metadata) as a point in Qdrant.
await SeedKnowledgeBaseIfEmptyAsync();

// ---- Step 2: interactive Q&A loop ----
while (true)
{
    Console.Write("\nAsk a question: ");
    var question = Console.ReadLine();

    if (string.IsNullOrWhiteSpace(question))
        continue;

    if (question.Equals("exit", StringComparison.OrdinalIgnoreCase))
        break;

    await AskAsync(question);
}

Console.WriteLine("Goodbye!");

// =====================================================================================
// RETRIEVAL — turn a query into an embedding, search Qdrant for the closest chunks
// =====================================================================================
async Task<List<(string Text, string Title, float Score)>> RetrieveAsync(string query, int topK)
{
    var queryVector = await EmbedAsync(query);

    var results = await qdrant.QueryAsync(
        collectionName: QdrantCollectionName,
        query: queryVector,
        limit: (ulong)topK);

    return results
        .Select(r => (
            Text: r.Payload["text"].StringValue,
            Title: r.Payload["title"].StringValue,
            Score: r.Score))
        .ToList();
}

// =====================================================================================
// AUGMENTATION — build a prompt that forces the model to answer ONLY from retrieved context
// This is the step that actually prevents hallucination: the instruction + the boundary
// between "context" and "question" is what makes this RAG instead of a normal chat call.
// =====================================================================================
string BuildAugmentedPrompt(string question, List<(string Text, string Title, float Score)> chunks)
{
    var contextBlock = string.Join(
        "\n\n",
        chunks.Select(c => $"### {c.Title}\n{c.Text}"));

    return $"""
        You are a helpful assistant. Answer the user's question using ONLY the information
        in the context below. If the answer isn't in the context, say "I don't have information
        about that" — do not guess or use outside knowledge.

        ## Context
        {contextBlock}

        ## Question
        {question}
        """;
}

// =====================================================================================
// GENERATION — retrieve, augment, then ask the model. This is the whole RAG pipeline
// tied together in one call.
// =====================================================================================
async Task AskAsync(string question)
{
    // 1. Retrieve
    var chunks = await RetrieveAsync(question, TopK);

    if (chunks.Count == 0)
    {
        Console.WriteLine("No relevant documents found in the knowledge base.");
        return;
    }

    Console.WriteLine($"Retrieved {chunks.Count} relevant chunk(s):");
    foreach (var c in chunks)
        Console.WriteLine($"  - {c.Title} (similarity: {c.Score:F3})");

    // 2. Augment
    var prompt = BuildAugmentedPrompt(question, chunks);

    // 3. Generate (streamed, same pattern as a normal chat call — RAG doesn't change this part)
    Console.Write("Answer: ");
    await foreach (var update in chatClient.GetStreamingResponseAsync(prompt))
        Console.Write(update.Text);
    Console.WriteLine();
}

// =====================================================================================
// Helper: embed a piece of text, truncated to EmbeddingDimensions.
// gemini-embedding-001 does NOT auto-normalize truncated vectors, so we L2-normalize
// manually — otherwise cosine similarity scores in Qdrant get skewed.
// =====================================================================================
async Task<float[]> EmbedAsync(string text)
{
    var options = new EmbeddingGenerationOptions { Dimensions = EmbeddingDimensions };
    var result = await embeddingGenerator.GenerateAsync([text], options);
    var vector = result[0].Vector.ToArray();

    var magnitude = MathF.Sqrt(vector.Sum(v => v * v));
    return magnitude == 0 ? vector : vector.Select(v => v / magnitude).ToArray();
}

// =====================================================================================
// Chunking — large documents need to be split before embedding. Why?
//   - Embedding models have a context limit and lose precision on very long text
//   - Smaller chunks give more precise retrieval (you find the exact paragraph, not
//     a whole document that's mostly irrelevant)
// We use a simple word-count sliding window with overlap so that a sentence sitting
// right on a chunk boundary still has surrounding context in at least one chunk.
// =====================================================================================
IEnumerable<string> ChunkText(string text, int chunkSizeWords, int overlapWords)
{
    var words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);

    for (int i = 0; i < words.Length; i += chunkSizeWords - overlapWords)
    {
        var chunk = string.Join(" ", words.Skip(i).Take(chunkSizeWords));
        if (!string.IsNullOrWhiteSpace(chunk))
            yield return chunk;

        if (i + chunkSizeWords >= words.Length)
            break; // reached the end, stop
    }
}

// =====================================================================================
// Indexing — chunk a document, embed each chunk, upsert into Qdrant.
// Each chunk becomes its own point, but keeps the parent document's title/category in
// its payload so retrieved results can still be attributed back to the source doc.
// =====================================================================================
async Task IndexDocumentAsync(string title, string category, string content)
{
    foreach (var chunk in ChunkText(content, ChunkSizeWords, ChunkOverlapWords))
    {
        var vector = await EmbedAsync(chunk);

        var point = new PointStruct
        {
            Id = Guid.NewGuid(),
            Vectors = vector,
            Payload =
            {
                ["text"] = chunk,
                ["title"] = title,
                ["category"] = category
            }
        };

        await qdrant.UpsertAsync(QdrantCollectionName, [point]);
    }
}

// =====================================================================================
// Seed data — this is your "knowledge base". In a real app this would come from a     
// database, a folder of files, a CMS, a support-ticket export, etc. For this tutorial
// we hardcode a few short docs (no chunking needed) plus one long doc (to show chunking).
// =====================================================================================
async Task SeedKnowledgeBaseIfEmptyAsync()
{
    var countResult = await qdrant.CountAsync(QdrantCollectionName);
    if (countResult > 0)
    {
        Console.WriteLine($"Knowledge base already has {countResult} chunk(s) indexed. Skipping seed.");
        return;
    }

    Console.WriteLine("Indexing knowledge base...");

    var shortDocs = new[]
    {
        (Title: "Refund Policy", Category: "Policies",
         Content: "Software purchases can be refunded within 30 days of purchase with proof of receipt. Digital downloads are non-refundable once activated."),

        (Title: "Hardware Warranty", Category: "Policies",
         Content: "All hardware products come with a 2-year warranty covering manufacturing defects. Extended warranties are available for purchase."),

        (Title: "Account Recovery", Category: "FAQ",
         Content: "To recover your account, click 'Forgot Password' on the login page. A reset link will be sent to your registered email within 5 minutes."),
    };

    foreach (var doc in shortDocs)
        await IndexDocumentAsync(doc.Title, doc.Category, doc.Content);

    // A longer document to demonstrate chunking in action — this alone will be split
    // into several overlapping chunks by ChunkText above.
    var longDoc = """
        Our shipping policy covers all regions we currently serve. Standard shipping
        takes 5 to 7 business days within the country and 10 to 15 business days for
        international orders. Expedited shipping is available at checkout for an
        additional fee and reduces delivery time to 2 to 3 business days domestically.
        Orders are processed within 24 hours on business days; orders placed on
        weekends or holidays are processed the next business day. Once an order ships,
        you will receive a tracking number by email. Lost packages should be reported
        within 30 days of the expected delivery date so we can open an investigation
        with the carrier. Damaged items must be reported within 48 hours of delivery
        with photo evidence for a replacement to be issued without a return. We do not
        ship hazardous materials internationally, and some electronics may be subject
        to additional customs fees that are the responsibility of the customer.
        """;

    await IndexDocumentAsync("Shipping Policy", "Policies", longDoc);

    Console.WriteLine("Indexing complete.");
}