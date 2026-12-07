
# Local RAG with Spring AI + Ollama + pgvector

## Introduction

I previously wrote an article on [setting up a local Spring AI + Ollama environment](https://www.bxmdm.com/archives/2024030801); this one builds on it to set up local RAG. RAG (Retrieval-Augmented Generation) is a common way to put LLMs to practical use. Because LLMs have limitations such as outdated knowledge and hallucinations, RAG first uses search to find relevant information in a local knowledge base, adds that information to the prompt as context, and then lets the LLM answer based on the prompt. This demo uses RAG to build a document Q&A application. As shown in the diagram, the overall document Q&A flow has two stages:

1. Data preparation: text data is converted into vectors by an embedding model and stored in a vector database.

2. User question: the question is converted into a vector by the embedding model and searched in the vector store; the matching text paragraphs are assembled into a prompt, which is sent to the LLM to get the answer.

```mermaid
graph LR  
    
    user[User] --> question[Question]
    doc[Text data] --> embedding[Embedding Model]  
    embedding --> docVector[Text vector]
    docVector --> VectorDatabase[Vector database]
    question[Question] --> embedding[Embedding Model] 
    embedding[Embedding Model]  --> questionVector[Question vector]
    questionVector[Question vector] --> VectorDatabase[Vector database]
    VectorDatabase[Vector database] --> docParagraph[Text paragraphs]
    docParagraph[Text paragraphs] --> prompt[Prompt]
    prompt[Prompt] --> llm[LLM]
    llm[LLM] --> answer[Answer]
    answer[Answer] --> user[User]
    
    style doc fill:#98FB98;
    style docVector fill:#98FB98;
    style user fill:#FF8C00;
    style question fill:#FF8C00;
    style questionVector fill:#FF8C00;
    style docParagraph fill:#FF8C00;
    style prompt fill:#FF8C00;
    style answer fill:#FF8C00;
```

In this demo the whole flow is implemented with Spring AI. Spring AI can call Ollama for chat and embeddings and supports pgvector for vector storage and search, so the chosen models and database are:

Model runtime: Ollama

Embedding model: mofanke/dmeta-embedding-zh (good Chinese support)

LLM: qwen:7b (good Chinese support)

Vector database: pgvector (PostgreSQL)



**Full source code:**

https://github.com/jianyuan1991/ragdemo

https://gitee.com/jianyuan/ragdemo

## Environment setup

### Ollama and models

Install Ollama locally

Download qwen:7b:

```powershell
ollama run qwen:7b
```

*For installing Ollama and downloading the qwen model, see [Setting up a local Spring AI + Ollama environment](https://www.bxmdm.com/archives/2024030801)*



Download the embedding model:

```powershell
ollama pull  mofanke/dmeta-embedding-zh
```

![dmeta-embedding-zh installed](./img/dmeta-embedding-zh-installed.png)



### pgvector

pgvector is a PostgreSQL extension that lets PostgreSQL store and search vector data. pgvector provides two index types, IVFFlat and HNSW; both are approximate nearest neighbor (ANN) indexes that speed up similarity search. Their main differences:

![IVFFlat vs HNSW](./img/IVFFlat-vs-HNSW.png)

pgvector also introduces three new operators for computing similarity: <-> – Euclidean distance, <#> – negative inner product, <=> – cosine distance

This demo runs pgvector in Docker:

```
docker run --name pgvector \
    -e POSTGRES_PASSWORD=postgres \
    -p 5432:5432 \
	-d pgvector/pgvector:pg16
```



## Implementation

### Data preparation

The demo reads text data from txt files. Spring AI ships a TextReader for txt files; part of its source is below. It is quite simple and does not parse the text content (parsing is important in RAG, as it directly affects search quality).

```java
String document = StreamUtils.copyToString(this.resource.getInputStream(), this.charset);

// Inject source information as a metadata.
this.customMetadata.put(CHARSET_METADATA, this.charset.name());
this.customMetadata.put(SOURCE_METADATA, this.resource.getFilename());

return List.of(new Document(document, this.customMetadata));
```

This demo reimplements txt reading: the text is split into paragraphs by line breaks, and a sliding window groups the paragraphs into documents. You can copy the TextReader code and create a new "ParagraphTextReader" class; part of the implementation:

```java
/**
* Default window size: 1
*/
private static final int DEFAULT_WINDOW_SIZE = 1;

/**
* Window size, in paragraphs, used for sliding-window reading
*/
private int windowSize = DEFAULT_WINDOW_SIZE;

public static final String START_PARAGRAPH_NUMBER = "startParagraphNumber";
public static final String END_PARAGRAPH_NUMBER = "endParagraphNumber";

/**
* Reads the text, splits it into paragraphs by line breaks and groups them with a sliding window of N paragraphs
*
* @return list of documents
*/
@Override
public List<Document> get() {
    try {

        List<Document> readDocuments = new ArrayList();
        String document = StreamUtils.copyToString(this.resource.getInputStream(), this.charset);

        // Inject source information as a metadata.
        this.customMetadata.put(CHARSET_METADATA, this.charset.name());
        this.customMetadata.put(SOURCE_METADATA, this.resource.getFilename());
		
        // split the text into paragraphs by line breaks
        List<String> paragraphs = Arrays.asList(document.split("\n"));

        // read the paragraphs with a sliding window
        int startIndex = 0;
        int endIndex = startIndex + this.windowSize;
        if (endIndex > paragraphs.size()) {
            readDocuments.add(this.toDocument(paragraphs, startIndex + 1, paragraphs.size()));
        } else {
            for (; endIndex <= paragraphs.size(); startIndex++, endIndex++) {
                readDocuments.add(this.toDocument(ListUtil.sub(paragraphs, startIndex, endIndex), startIndex + 1, endIndex));
            }
        }
        return readDocuments;
    } catch (IOException e) {
        throw new RuntimeException(e);
    }
}

/**
 * Wraps paragraphs into a document
 * @param paragraphList list of paragraphs
 * @param startParagraphNum number of the first paragraph
 * @param endParagraphNum number of the last paragraph
 * @return document
 */
private Document toDocument(List<String> paragraphList, int startParagraphNum, int endParagraphNum) {
    Document doc = new Document(String.join("\n", paragraphList));
    doc.getMetadata().putAll(this.customMetadata);
    doc.getMetadata().put(START_PARAGRAPH_NUMBER, startParagraphNum);
    doc.getMetadata().put(END_PARAGRAPH_NUMBER, endParagraphNum);
    return doc;
}
```



Create a file upload endpoint that accepts txt files:

```java
@PostMapping("/upload")
public ResponseEntity upload(@RequestBody MultipartFile file) {
    documentService.uploadDocument(file);
    return ResponseEntity.ok("success");
}
```



DocumentService handles upload and parsing and stores the data with Spring AI's VectorStore:

```java
@Autowired
private VectorStore vectorStore;

private static final String PATH = "D:\\demo\\ai\\path\\";

/**
 * Parses a txt document with Spring AI
 *
 * @param file
 * @throws MalformedURLException
 */
public void uploadDocument(MultipartFile file) {
    // save the file locally
    String textResource = file.getOriginalFilename();
    // check that the file is a TXT
    if (!textResource.endsWith(".txt")) {
        throw new RuntimeException("Only txt files are supported");
    }
    String filepath = PATH + textResource;
    File file1 = new File(filepath);
    if(file1.exists()){
        throw new RuntimeException("File already exists");
    }
    try {
        file.transferTo(file1);
    } catch (Exception e) {
        e.printStackTrace();
    }
    List<Document> documentList = paragraphTextReader(file1);
    vectorStore.add(documentList);
}

private List<Document> paragraphTextReader(File file) {
    List<Document> docs = null;
    try {
        // sliding window size is set to 5 here
        ParagraphTextReader reader = new ParagraphTextReader(new FileUrlResource(file.toURI().toURL()), 5);
        reader.getCustomMetadata().put("filename", file.getName());
        reader.getCustomMetadata().put("filepath", file.getAbsolutePath());
        docs = reader.get();
    } catch (Exception e) {
        e.printStackTrace();
    }
    return docs;
}
```



### User questions

To answer a question, first search the vector store for matching paragraphs. Since the text was read with a sliding window, the search results need to be merged:

```java
/**
 * Merges a list of documents
 * @param documentList list of documents
 * @return merged list of documents
 */
private List<Document> mergeDocuments(List<Document> documentList) {
	List<Document> mergeDocuments = new ArrayList();
	// group by document source
	Map<String, List<Document>> documentMap = documentList.stream().collect(Collectors.groupingBy(item -> ((String) item.getMetadata().get("source"))));
	for (Entry<String, List<Document>> docListEntry : documentMap.entrySet()) {
		// get the largest end paragraph number
		int maxParagraphNum = (int) docListEntry.getValue()
				.stream().max(Comparator.comparing(item -> ((int) item.getMetadata().get(END_PARAGRAPH_NUMBER)))).get().getMetadata().get(END_PARAGRAPH_NUMBER);
		// build an empty array for merging paragraphs, sized by the largest end paragraph number
		String[] paragraphs = new String[maxParagraphNum];
		// used to find the smallest start paragraph number
		int minParagraphNum = maxParagraphNum;
		for (Document document : docListEntry.getValue()) {
			// split the document content into paragraphs by line breaks
			String[] tempPs = document.getContent().split("\n");
			// get the document's start paragraph number
			int startParagraphNumber = (int) document.getMetadata().get(START_PARAGRAPH_NUMBER);
			if (minParagraphNum > startParagraphNumber) {
				minParagraphNum = startParagraphNumber;
			}
			// copy the document's paragraphs into the merge array
			System.arraycopy(tempPs, 0, paragraphs, startParagraphNumber-1, tempPs.length);
		}
		// drop empty slots and join paragraphs into the document content
		Document mergeDoc = new Document(ArrayUtil.join(ArrayUtil.removeNull(paragraphs), "\n"));
		// merge metadata
		mergeDoc.getMetadata().putAll(docListEntry.getValue().get(0).getMetadata());
		// set metadata: start paragraph number
		mergeDoc.getMetadata().put(START_PARAGRAPH_NUMBER, minParagraphNum);
		// set metadata: end paragraph number
		mergeDoc.getMetadata().put(END_PARAGRAPH_NUMBER, maxParagraphNum);
		mergeDocuments.add(mergeDoc);
	}
	return mergeDocuments;
}

/**
	 * Searches the vector store by keyword
	 *
	 * @param keyword search keyword
	 * @return list of documents
	 */
public List<Document> search(String keyword) {
    return mergeDocuments(vectorStore.similaritySearch(keyword));
}
```



Next, build the prompt and call the LLM:

```java
/**
 * Q&A: answers based on the input
 * @param message user input
 * @return answer
 */
public String chat(String message) {
	// search for relevant documents
	List<Document> documents = search(message);
	
	// extract the text content
	String content = documents.stream()
			.map(Document::getContent)
			.collect(Collectors.joining("\n"));
	
	// build the prompt and call the LLM
	String chatResponse = ollamaChatClient.call(getChatPrompt2String(message, content));
	return chatResponse;
}

/**
 * Builds the prompt
 * @param message question
 * @param context context
 * @return prompt
 */
private String getChatPrompt2String(String message, String context) {
	String promptText = """
			Answer "%s" using only the following content:
			%s
			""";
	return String.format(promptText, message, context);
}
```



Then add an endpoint for asking questions:

```java
@GetMapping("/chat")
public ResponseEntity chat(@RequestParam String message) {
    return ResponseEntity.ok(documentService.chat(message));
}
```



Configuration

Finally, configure the vector database, the embedding model and the chat model in application.yml:

```yaml
spring:
  datasource:
    url: jdbc:postgresql://192.168.3.220:5432/postgres
    username: postgres
    password: postgres
  ai:
    vectorstore:
      pgvector:
      	## embedding vector dimensions; 768 matches the vectors returned by nomic-embed-text
        dimensions: 768
    ollama:
      base-url: http://localhost:11434
      chat:
        model: qwen:7b
      embedding:
        model: nomic-embed-text
```



To find the embedding model's vector dimensions, you can write a test:

```java
@Autowired
private EmbeddingClient embeddingClient;

@Test
void embeddingDimensionsTest(){
    // print the dimensions of the embedding model's vectors
	System.out.println(embeddingClient.dimensions());
}
```





## Testing

### Uploading data

The Spring AI introduction from [Spring AI :: Spring AI Reference](https://docs.spring.io/spring-ai/reference/index.html) is used as test data:

```
The Spring AI project aims to streamline the development of applications that incorporate artificial intelligence functionality without unnecessary complexity.
The project draws inspiration from notable Python projects such as LangChain and LlamaIndex, but Spring AI is not a direct port of those projects. The project was founded with the belief that the next wave of Generative AI applications will not be only for Python developers but will be ubiquitous across many programming languages.
At its core, Spring AI provides abstractions that serve as the foundation for developing AI applications. These abstractions have multiple implementations, enabling easy component swapping with minimal code changes.
Spring AI provides the following features:
1. Support for all major model providers such as OpenAI, Microsoft, Amazon, Google, and Huggingface.
2. Supported model types are Chat and Text to Image, with more on the way.
3. Portable API across AI providers for Chat and Embedding models. Both synchronous and stream API options are supported. Dropping down to access model-specific features is also supported.
4. Mapping of AI model output to POJOs.
5. Support for all major vector database providers such as Azure Vector Search, Chroma, Milvus, Neo4j, PostgreSQL/PGVector, PineCone, Qdrant, Redis, and Weaviate.
6. Portable API across Vector Store providers, including a novel SQL-like metadata filter API that is also portable.
7. Function calling.
8. Spring Boot Auto Configuration and Starters for AI Models and Vector Stores.
9. ETL framework for Data Engineering.
This feature set lets you implement common use cases such as "Q&A over your documentation" or "Chat with your documentation."
The concepts section provides a high-level overview of AI concepts and their representation in Spring AI.
The Getting Started section shows you how to create your first AI application. Subsequent sections delve into each component and common use cases with a code-focused approach.
```



Call the endpoint with Postman:

![Postman file upload test](./img/postman-upload-test.png)

This demo uses pgvector as the vector database. On startup Spring AI connects to pgvector and creates the vector_store table automatically; you can also create it manually in advance:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS hstore;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS vector_store (
	id uuid DEFAULT uuid_generate_v4() PRIMARY KEY,
	content text,
	metadata json,
	embedding vector(768) -- 768 is the dimension of the nomic-embed-text embedding model
);

CREATE INDEX ON vector_store USING HNSW (embedding vector_cosine_ops);
```



After testing you can query the vector_store table:

![pgvector data query](./img/pgvector-data-query.png)



### Q&A test

With the data prepared, test Q&A by calling the endpoint with Postman:

![Postman Q&A test](./img/postman-qa-test.png)

*Running an LLM on a local CPU is still too slow: one request took over a minute and a half.*



## Summary

Spring AI with Ollama and pgvector makes it easy to build a RAG document Q&A application. RAG quality depends on document splitting, embeddings, paragraph search, the prompt template and the LLM itself; these are the places to look when optimizing.



**References:**

[pgvector/pgvector: Open-source vector similarity search for Postgres (github.com)](https://github.com/pgvector/pgvector)

[PGvector :: Spring AI Reference](https://docs.spring.io/spring-ai/reference/api/vectordbs/pgvector.html)

[Ollama Chat :: Spring AI Reference](https://docs.spring.io/spring-ai/reference/api/clients/ollama-chat.html)

[Ollama Embeddings :: Spring AI Reference](https://docs.spring.io/spring-ai/reference/api/embeddings/ollama-embeddings.html)

[qwen (ollama.com)](https://ollama.com/library/qwen)

[mofanke/dmeta-embedding-zh (ollama.com)](https://ollama.com/mofanke/dmeta-embedding-zh)