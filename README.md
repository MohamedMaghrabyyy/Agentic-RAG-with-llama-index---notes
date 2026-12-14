# **Agentic RAG with LlamaIndex**

## **Overview**

Traditional predefined RAG pipelines are useful for simple retrieval tasks that don't require many steps or operations.

However, agentic RAG introduces an agent that can dynamically decide which tools or retrieval operations to use depending on the user's query. This is useful when dealing with multiple data sources, retrieval strategies, or operations that require different approaches.

The first example in this lesson demonstrates a simple router-based approach to agentic RAG. The second extends this concept through function calling, allowing the LLM to select tools and infer the arguments needed to execute them.

## **LlamaIndex**

### **Documents, Nodes, and Chunks**

- **Document:** The original input data, such as a PDF.
- **Chunk:** A portion of the original document created during text splitting.
- **Node:** LlamaIndex's data abstraction representing a piece of content. It can contain text, metadata, relationships to other nodes, and other information.

In this example, LlamaIndex uses a `SentenceSplitter` to split documents into approximately fixed-size chunks (1024 tokens), splitting on sentence boundaries. These chunks are represented as nodes.

### **Indices**

An index organizes data and determines its retrieval behavior. Different indices can have different retrieval strategies.

In this example, two indices are created over the same nodes:

- **VectorStoreIndex:** Uses text embeddings to retrieve the most semantically similar nodes to the user's query. Useful for answering specific questions.
- **SummaryIndex:** Returns all nodes in the index rather than retrieving based on semantic similarity. Useful for summarization because the LLM can synthesize an answer using the entire document.

You can configure the LLM and embedding model using LlamaIndex's global `Settings` object.

### **Query Engines and Query Tools**

- **Query Engine:** An interface over an index that combines retrieval with LLM response synthesis.
- **Query Tool:** A query engine wrapped with metadata, particularly a description explaining what types of questions it can answer.

The description is important because the router uses it to decide which tool is appropriate.

In this example, we create:

- A summary query engine using the SummaryIndex.
- A vector query engine using the VectorStoreIndex.
- A query tool for each engine with a description of its intended use.

## **Router**

A router dynamically selects which query engine/tool to use based on the user's query.

LlamaIndex provides different selectors:

### **LLM Selector**

- Prompts an LLM to select the appropriate query engine.
- The LLM generates a JSON response.
- LlamaIndex parses the JSON to determine which query engine to invoke.

### **Pydantic Selector**

- Uses function-calling APIs supported by models such as OpenAI.
- Instead of generating raw JSON text, the model produces a structured selection object represented using Pydantic.
- Provides a more structured way of obtaining and validating the selection.

Both selectors rely on an LLM to make the selection. The main difference is how the selection is generated and represented.

Each selector can also have two configurations:

- **Single Selector:** Selects one query engine.
- **Multi Selector:** Can select multiple query engines.

### **RouterQueryEngine**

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

## **Function Calling**

### **Overview**

In traditional RAG, the LLM is mainly used for response synthesis after retrieval.

The router introduced above already uses an LLM to select a query engine. Function calling extends this idea: the LLM can select a function to execute **and infer the arguments** that should be passed to it.

This allows the LLM to dynamically interact with external functionality, such as vector databases, and configure retrieval operations based on the user's query.

### **FunctionTool**

LlamaIndex provides `FunctionTool`, which wraps a Python function and exposes it to an LLM.

The function's signature and docstring are important because they describe the tool and tell the LLM how to use it.

For example:

```
def add(x: int, y: int) -> int:    """Add two numbers together."""    return x + y
```

The information exposed to the LLM includes:

- Function name.
- Docstring (description).
- Parameter names.
- Parameter types from type annotations.
- Other parameter information, such as which arguments are required or optional.

**The function implementation itself is NOT passed to the LLM.** The LLM only receives the tool's interface/definition. When the LLM calls the tool, the application executes the actual Python function and returns its result.

### **RouterQueryEngine vs. Function Calling**

Both approaches use an LLM to select an appropriate tool, but they differ in what the LLM can decide.

- **RouterQueryEngine:** The LLM selects which predefined query engine/pipeline to execute.
- **Function Calling:** The LLM selects which function to execute AND infers the arguments to pass to it.

Function calling therefore provides more flexibility because the LLM can dynamically configure operations through function arguments rather than simply choosing between predefined pipelines.

LlamaIndex's `predict_and_call` method accepts a set of tools and a prompt or chat messages. The LLM decides which tool to call and what arguments to pass. LlamaIndex then executes the function and returns the result.

### **How Function Calling Works**

1. The LLM receives the available tool definitions.
2. It selects the appropriate tool.
3. It infers the required arguments.
4. The application executes the corresponding Python function.
5. The function's result is returned and used to generate the final response.

## **Metadata Filtering**

Function calling can also be used to dynamically infer metadata filters for more precise retrieval.

### **Metadata in Nodes**

When documents are loaded and split into nodes, metadata from the original documents can be propagated to the nodes.

For example, the PDF reader extracts metadata such as:

- `page_label`
- `file_name`
- `file_type`
- `file_size`
- Creation and modification dates

Each node can therefore contain metadata identifying which page it belongs to, among other information.

You can inspect a node's content and metadata using:

```
node.get_content(metadata_mode="all")
```

### **Metadata Filters**

LlamaIndex supports metadata filtering through `MetadataFilters` and `MetadataFilter`.

For example, we can filter nodes to only retrieve those whose `page_label` equals `"2"`.

```
filters = MetadataFilters(    filters=[        MetadataFilter(            key="page_label",            value="2",            operator=FilterOperator.EQ        )    ])
```

These filters can be passed to the vector query engine to restrict retrieval to nodes matching the specified metadata.

### **Exposing Metadata Filtering Through Function Arguments**

Instead of manually specifying metadata filters, we can wrap vector retrieval inside a Python function that accepts the query and metadata filters as arguments.

For example:

```
def vector_query(query: str, page_numbers: list[int]) -> str:    """Perform vector search over the document, filtered by page numbers."""    # Construct metadata filters using page_numbers    # Execute vector retrieval with those filters    # Return the results
```

We then wrap this function using `FunctionTool`.

The function's signature and docstring are exposed to the LLM, allowing it to understand that it can perform vector searches with page-number filters.

### **Letting the LLM Infer the Arguments**

Instead of manually specifying metadata filters, the LLM can infer them from the user's query.

For example:

**User query:**

> What are the high-level results of MetaGPT as described on page two?

The LLM infers the following arguments:

```
query = "What are the high-level results of MetaGPT?"page_numbers = [2]
```

It then calls `vector_query` with these arguments.

The Python function constructs the appropriate metadata filters and executes the vector search. The returned results contain nodes matching the specified page number.

**The important distinction:**

- The LLM determines which filters to apply and their values.
- The Python function constructs the metadata filters.
- LlamaIndex executes the filtered retrieval.

Metadata filtering is implemented in code, not directly by the LLM. The LLM simply infers the appropriate arguments and passes them to the function.

Metadata is not limited to page numbers. You can attach other metadata, such as section IDs, headers, footers, or other information, and expose corresponding filtering capabilities through your functions.

## **Combining Tool Calling with Routing**

We can combine the summary tool from the previous lesson with the vector search tool that supports metadata filtering.

Now the LLM has two responsibilities:

1. Select the appropriate tool.
2. If it selects vector search, infer the appropriate arguments, including metadata filters.

For example:

| User query                                         | Selected tool | Arguments             |
| -------------------------------------------------- | ------------- | --------------------- |
| Summarize the paper                                | Summary tool  | None                  |
| What are the high-level results on page 8?         | Vector tool   | Query + page number 8 |
| What are the comparisons with chapter 5 on page 8? | Vector tool   | Query + page number 8 |

This creates a more flexible tool-calling system where the LLM can both choose the appropriate operation and dynamically configure it.

## **Putting Everything Together**

All the previous steps can be wrapped into a single helper function that takes a file path and builds a `RouterQueryEngine` with both vector search and summarization capabilities.

The user can then simply pass a query to the router, which dynamically selects the appropriate query engine and returns the response.

With function calling, we can extend this setup by exposing parameterized functions as tools. The LLM can select between the summary and vector search tools and, when using vector search, infer additional arguments such as page numbers to filter the retrieved nodes.

## **Key Takeaways**

- **VectorStoreIndex:** Uses embeddings to retrieve semantically similar nodes.
- **SummaryIndex:** Returns all nodes in the index, making it useful for summarization.
- **QueryEngine:** Provides an interface over an index, combining retrieval and response synthesis.
- **QueryTool:** Wraps a query engine with metadata describing its intended use.
- **RouterQueryEngine:** Uses an LLM selector to choose between predefined query engines.
- **LLM Selector:** Uses an LLM-generated JSON response that LlamaIndex parses to obtain the selection.
- **Pydantic Selector:** Uses structured output/function calling to produce a Pydantic selection object.
- **FunctionTool:** Wraps Python functions and exposes their interfaces to LLMs.
- **Function Calling:** Extends the router concept by allowing the LLM to infer function arguments in addition to selecting the function.
- **Tool definitions:** The LLM receives the function's name, description, and parameter information, not its implementation.
- **Metadata Filtering:** Metadata can be attached to nodes and used to filter retrieval.
- **Dynamic Filtering:** Function arguments allow the LLM to infer metadata filters from the user's query, while the actual filtering logic remains in Python/LlamaIndex.
