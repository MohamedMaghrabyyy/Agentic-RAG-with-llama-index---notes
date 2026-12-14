# Agentic-RAG-with-llama-index---notes
My notes on agentic RAG with llamaindex course on deeplearning.ai

# Agentic RAG with LlamaIndex

## Overview

Traditional predefined RAG pipelines are useful for simple retrieval tasks that don't require many steps or operations.

However, agentic RAG introduces an agent that can dynamically decide which tools or retrieval operations to use depending on the user's query. This is useful when dealing with multiple data sources, retrieval strategies, or operations that require different approaches.

The first example in this lesson demonstrates a simple router-based approach to agentic RAG.

## LlamaIndex

### Documents, Nodes, and Chunks

- **Document:** The original input data, such as a PDF.
- **Chunk:** A portion of the original document created during text splitting.
- **Node:** LlamaIndex's data abstraction representing a piece of content. It can contain text, metadata, relationships to other nodes, and other information.

In this example, LlamaIndex uses a `SentenceSplitter` to split documents into approximately fixed-size chunks (1024 tokens), splitting on sentence boundaries. These chunks are represented as nodes.

### Indices

An index organizes data and determines its retrieval behavior. Different indices can have different retrieval strategies.

In this example, two indices are created over the same nodes:

- **VectorStoreIndex:** Uses text embeddings to retrieve the most semantically similar nodes to the user's query. Useful for answering specific questions.
- **SummaryIndex:** Returns all nodes in the index rather than retrieving based on semantic similarity. Useful for summarization because the LLM can synthesize an answer using the entire document.

You can configure the LLM and embedding model using LlamaIndex's global `Settings` object.

### Query Engines and Query Tools

- **Query Engine:** An interface over an index that combines retrieval with LLM response synthesis.
- **Query Tool:** A query engine wrapped with metadata, particularly a description explaining what types of questions it can answer.

The description is important because the router uses it to decide which tool is appropriate.

In this example, we create:
- A summary query engine using the SummaryIndex.
- A vector query engine using the VectorStoreIndex.
- A query tool for each engine with a description of its intended use.

## Router

A router dynamically selects which query engine/tool to use based on the user's query.

LlamaIndex provides different selectors:

### LLM Selector

- Prompts an LLM to select the appropriate query engine.
- The LLM generates a JSON response.
- LlamaIndex parses the JSON to determine which query engine to invoke.

### Pydantic Selector

- Uses function-calling APIs supported by models such as OpenAI.
- Instead of generating raw JSON text, the model produces a structured selection object represented using Pydantic.
- Provides a more structured way of obtaining and validating the selection.

Both selectors rely on an LLM to make the selection. The main difference is how the selection is generated and represented.

Each selector can also have two configurations:

- **Single Selector:** Selects one query engine.
- **Multi Selector:** Can select multiple query engines.

### RouterQueryEngine

The `RouterQueryEngine` takes:
- A selector (e.g., `LLMSingleSelector`).
- A collection of query engine tools.

The selector decides which query engine to invoke based on the user query and the tools' descriptions.

For example:
- "What is a summary of the document?" → Selects the Summary Tool.
- "How do agents share information with other agents?" → Selects the Vector Tool.

The selected query engine then retrieves the relevant context and synthesizes the final response.

The verbose output can be enabled to inspect the intermediate routing decisions.

You can also inspect `response.source_nodes` to see which nodes were used to generate the response. In the summarization example, all 34 nodes were returned, confirming that the SummaryIndex retrieves the entire document.

## Putting Everything Together

All the previous steps can be wrapped into a single helper function that takes a file path and builds a `RouterQueryEngine` with both vector search and summarization capabilities.

The user can then simply pass a query to the router, which dynamically selects the appropriate query engine and returns the response.
