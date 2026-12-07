package com.bxmdm.ragdemo.reader;

import cn.hutool.core.collection.ListUtil;
import java.io.IOException;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import org.springframework.ai.document.Document;
import org.springframework.ai.document.DocumentReader;
import org.springframework.core.io.DefaultResourceLoader;
import org.springframework.core.io.Resource;
import org.springframework.util.StreamUtils;

/**
 * @Description: Paragraph-based text reader
 * @Author: jay
 * @Date: 2024/3/19 9:05
 * @Version: 1.0
 */
public class ParagraphTextReader implements DocumentReader {

	public static final String CHARSET_METADATA = "charset";

	public static final String SOURCE_METADATA = "source";

	/**
	 * Input resource to load the text from.
	 */
	private final Resource resource;

	/**
	 * @return Character set to be used when loading data from the
	 */
	private Charset charset = StandardCharsets.UTF_8;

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

	private final Map<String, Object> customMetadata = new HashMap<>();

	public ParagraphTextReader(String resourceUrl) {
		this(new DefaultResourceLoader().getResource(resourceUrl));
	}

	public ParagraphTextReader(Resource resource) {
		Objects.requireNonNull(resource, "The Spring Resource must not be null");
		this.resource = resource;
	}

	public ParagraphTextReader(String resourceUrl, int windowSize) {
		this(new DefaultResourceLoader().getResource(resourceUrl), windowSize);
	}

	public ParagraphTextReader(Resource resource, int windowSize) {
		Objects.requireNonNull(resource, "The Spring Resource must not be null");
		this.resource = resource;
		this.windowSize = windowSize;
	}

	public void setCharset(Charset charset) {
		Objects.requireNonNull(charset, "The charset must not be null");
		this.charset = charset;
	}

	public Charset getCharset() {
		return this.charset;
	}

	/**
	 * Metadata associated with all documents created by the loader.
	 *
	 * @return Metadata to be assigned to the output Documents.
	 */
	public Map<String, Object> getCustomMetadata() {
		return this.customMetadata;
	}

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

			List<String> paragraphs = Arrays.asList(document.split("\n"));

			// read with a sliding window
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
	 *
	 * @param paragraphList     list of paragraphs
	 * @param startParagraphNum number of the first paragraph
	 * @param endParagraphNum   number of the last paragraph
	 * @return document
	 */
	private Document toDocument(List<String> paragraphList, int startParagraphNum, int endParagraphNum) {
		Document doc = new Document(String.join("\n", paragraphList));
		doc.getMetadata().putAll(this.customMetadata);
		doc.getMetadata().put(START_PARAGRAPH_NUMBER, startParagraphNum);
		doc.getMetadata().put(END_PARAGRAPH_NUMBER, endParagraphNum);
		return doc;
	}

}
