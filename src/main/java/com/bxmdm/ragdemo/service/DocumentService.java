package com.bxmdm.ragdemo.service;

import static com.bxmdm.ragdemo.reader.ParagraphTextReader.END_PARAGRAPH_NUMBER;
import static com.bxmdm.ragdemo.reader.ParagraphTextReader.START_PARAGRAPH_NUMBER;

import cn.hutool.core.util.ArrayUtil;
import com.bxmdm.ragdemo.reader.ParagraphTextReader;
import java.io.File;
import java.net.MalformedURLException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.stream.Collectors;
import org.springframework.ai.document.Document;
import org.springframework.ai.ollama.OllamaChatClient;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.core.io.FileUrlResource;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

/**
 * @Description: Document service
 * @Author: jay
 * @Date: 2024/3/18 10:02
 * @Version: 1.0
 */
@Service
public class DocumentService {

	@Autowired
	private VectorStore vectorStore;

	@Autowired
	private OllamaChatClient ollamaChatClient;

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
		if (file1.exists()) {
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
			ParagraphTextReader reader = new ParagraphTextReader(new FileUrlResource(file.toURI().toURL()), 5);
			reader.getCustomMetadata().put("filename", file.getName());
			reader.getCustomMetadata().put("filepath", file.getAbsolutePath());
			docs = reader.get();
		} catch (Exception e) {
			e.printStackTrace();
		}
		return docs;
	}

	/**
	 * Merges a list of documents
	 *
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
				System.arraycopy(tempPs, 0, paragraphs, startParagraphNumber - 1, tempPs.length);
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

	/**
	 * Q&A: answers based on the input
	 *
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
	 *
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
}
