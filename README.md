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

# Agentic RAG with LlamaIndex — Agent Reasoning Loop

## Overview

So far, queries have been handled in a single forward pass: given a query, the LLM selects the appropriate tool, passes the required parameters, and returns a response.

However, this is limiting when dealing with complex queries that require multiple steps or vague queries that need clarification.

An agent introduces a **reasoning loop** that allows it to:
- Break down complex queries into smaller tasks.
- Execute multiple tool calls.
- Use previous results to decide what to do next.
- Maintain conversation history.
- Incorporate additional user input during execution.

In this lesson, we use LlamaIndex's `FunctionCallingAgentWorker` and `AgentRunner`.

## Agent Architecture

In LlamaIndex, an agent consists of two main components:

### Agent Worker

The `FunctionCallingAgentWorker` is responsible for executing the next step of a task.

Given the existing conversation history, memory, task state, and current user input, it:
1. Uses function calling to decide which tool to call next.
2. Calls the selected tool with the appropriate arguments.
3. Evaluates the result and decides whether another tool call is needed or whether it can return a final response.

The worker is provided with the available tools and the LLM.

### Agent Runner

The `AgentRunner` acts as the overall task dispatcher and orchestrator.

It is responsible for:
- Creating and managing tasks.
- Orchestrating the execution of the agent worker.
- Tracking the steps performed for each task.
- Managing the overall agent execution.
- Returning the final response to the user.

The agent runner provides the high-level interface for interacting with the agent.

## Setting Up the Agent

We use the same MetaGPT paper and the tools created in the previous lessons:

- **Vector search tool:** Retrieves relevant nodes from the document.
- **Summary tool:** Summarizes the document.

We then initialize the function-calling agent worker and pass it the tools and LLM.

```python
agent_worker = FunctionCallingAgentWorker.from_tools(
    [vector_tool, summary_tool],
    llm=llm,
    verbose=True
)

agent = AgentRunner(agent_worker)
```

The `verbose=True` option allows us to inspect intermediate outputs and tool calls.

## High-Level Agent Interface

The simplest way to interact with the agent is through `agent.query()` or `agent.chat()`.

### Multi-Step Queries

Consider the following query:

> Tell me about the agent roles in MetaGPT and then how they communicate with each other.

Instead of answering in a single forward pass, the agent breaks the question into steps:

1. It first investigates the different agent roles in MetaGPT, using the summary tool.
2. It uses the result and its reasoning to determine the next question: how the agents communicate with each other.
3. It retrieves the relevant information using another tool.
4. It combines the results and conversation history to generate the final response.

This demonstrates how an agent can perform multiple tool calls and use intermediate results to decide what to do next.

The tool selected is not necessarily always the most precise one. For example, the vector tool might provide more relevant context for a specific question than the summary tool. The agent's tool selection depends on the LLM's capabilities and judgment.

### Inspecting Sources

Similar to previous lessons, we can inspect `response.source_nodes` to trace the sources used to generate the response.

This is particularly important for multi-step queries, where we want to understand which retrieved information contributed to the final answer.

## Conversational Memory

Calling `agent.query()` performs a one-off query and does not preserve conversational state.

To maintain conversation history across interactions, we use `agent.chat()`.

The agent maintains a conversational memory buffer. By default, this is a rolling buffer of conversation items that depends on the LLM's context window. The memory implementation can also be customized.

This allows the agent to use previous messages when deciding what tool to call and what action to take next.

### Example

First, ask:

> Tell me about the evaluation datasets used.

The agent uses the summary tool to retrieve the evaluation datasets mentioned in MetaGPT.

Then, ask a follow-up question:

> Tell me the results over one of the above datasets.

The agent understands that "one of the above datasets" refers to the previous conversation. It uses the conversation history to identify a dataset (HumanEval in this example), then calls the vector tool to retrieve the relevant results.

The important point is that the agent uses both the current query and previous conversation history to determine its next action.

## Low-Level Agent Interface

LlamaIndex also provides a lower-level interface that allows us to control and inspect the execution of an agent step by step.

This is useful for two main reasons:

- **Debugging:** Inspect each execution step, understand where the agent fails, and experiment with different inputs.
- **Steerability:** Inject user feedback or additional instructions while the agent is executing a larger task, rather than waiting for the entire task to finish.

For example, an application could use an asynchronous queue to receive user input during execution and interrupt or modify the agent's ongoing task.

### Creating a Task

Instead of immediately querying the agent, we can create a task explicitly:

```python
task = agent.create_task(
    "Tell me about the agent roles in MetaGPT and then how they communicate with each other."
)
```

The returned task object contains the original input and additional state associated with the task.

### Executing a Single Step

We can execute one step at a time using the task ID:

```python
step_output = agent.run_step(task.task_id)
```

The agent executes the next step of the task and returns a step output.

For the example query, the first step calls the summary tool to retrieve information about agent roles in MetaGPT. The agent then stops instead of completing the entire task.

### Inspecting Task Progress

We can inspect the completed steps:

```python
completed_steps = agent.get_completed_steps(task.task_id)
```

We can also inspect the upcoming steps:

```python
upcoming_steps = agent.get_upcoming_steps(task.task_id)
```

These methods allow us to inspect:
- The number of completed steps.
- The output produced so far.
- The number of upcoming steps.
- The task step objects and their inputs.

In the example, the upcoming step has no explicit external input because the agent can generate its next action from the existing conversation history and task state.

This means we can pause execution at any point and inspect intermediate results without completing the entire agent workflow.

### Injecting User Input During Execution

One of the most useful features of the low-level interface is the ability to inject additional user input while a task is still running.

For example, after the first step, we can provide additional input:

> What about how agents share information?

This was not part of the original task query.

The additional input is added to the agent's memory and can influence its next action. The agent then uses the new input and existing conversation history to continue execution.

```python
step_output = agent.run_step(
    task.task_id,
    input="What about how agents share information?"
)
```

The agent uses this input to retrieve information about how agents communicate and share information in MetaGPT.

We can inspect whether the current step is the last one:

```python
step_output.is_last
```

Once the task is complete, we can obtain the final response:

```python
response = agent.finalize_response(task.task_id)
```

This provides the final synthesized answer from the task's execution.

## Key Takeaways

- **Agent Worker:** Executes individual agent steps, selects tools, provides arguments, and decides whether further actions are required.
- **Agent Runner:** Orchestrates the overall task, manages execution, tracks steps, and returns the final response.
- **Reasoning Loop:** Allows an agent to break complex queries into multiple steps, execute tools, and use intermediate results to decide what to do next.
- **`agent.query()`:** Provides a one-off query interface without preserving conversational state.
- **`agent.chat()`:** Maintains conversational history across interactions using memory.
- **Conversational Memory:** Allows the agent to use previous messages when deciding its next action.
- **Low-Level Interface:** Allows developers to execute tasks step by step, inspect progress, and debug agent behavior.
- **User Input Injection:** Allows additional instructions or feedback to be provided while a task is still executing.
- **`agent.finalize_response()`:** Produces the final response after task execution.

The main idea is that an agent is not limited to a single tool call. It can maintain state, execute multiple steps, reason over intermediate results, and adapt its execution based on additional user input.

# Agentic RAG with LlamaIndex — Multi-Document Agents

## Overview

In the previous lesson, we built an agent that can reason over a single document, execute multiple tool calls, and maintain conversational memory.

In this lesson, we extend the agent to handle multiple documents.

### Multiple Documents

The basic approach is straightforward:

1. Create a vector query engine and a summary query engine for each document.
2. Wrap each query engine in a tool with an appropriate description.
3. Combine all the tools into a single list and pass them to the function-calling agent.

For example, with three papers, we have six tools in total:
- A vector search tool for each paper.
- A summary tool for each paper.

The agent can then select the appropriate tools to answer questions about individual documents or multiple documents.

For example:
- Ask about the evaluation dataset used in LongLoRA and its evaluation results.
- Ask for summaries of both Self-RAG and LongLoRA.

The agent can call multiple tools sequentially and combine their outputs to synthesize the final response.

## Scaling to Many Documents

The previous approach becomes problematic as the number of documents increases.

If we have 11 documents, we end up with 22 tools. With hundreds or thousands of documents, passing every tool definition to the LLM becomes impractical.

This introduces several problems:

- **Context window:** All tool definitions and descriptions consume tokens and may not fit in the LLM's context window.
- **Cost and latency:** More tools mean larger prompts, increasing token usage and latency.
- **Tool selection accuracy:** Having too many choices can confuse the LLM and make it harder to select the appropriate tool.

### Solution: Tool Retrieval

Instead of passing all available tools to the agent, we first retrieve a small set of relevant tools based on the user's query.

This is similar to traditional RAG, but instead of retrieving relevant document chunks, we retrieve relevant tools.

The workflow becomes:

1. The user submits a query.
2. We retrieve the most relevant tools for that query.
3. We pass only those tools to the agent.
4. The agent reasons over the selected tools, executes them, and synthesizes the final response.

At its simplest, tool retrieval can use top-k vector search. However, more advanced retrieval techniques can also be used.

## ObjectIndex and ObjectRetriever

### ObjectIndex

LlamaIndex provides an `ObjectIndex` abstraction to index Python objects, such as tools.

Since tools are Python objects rather than ordinary text documents, we need a way to represent and index them.

The ObjectIndex handles this by serializing objects into a string representation that can be indexed and retrieved, then returning the original objects when retrieved.

In this example, we use a `VectorStoreIndex` as the underlying index and wrap it with an `ObjectIndex`.

```python
object_index = ObjectIndex.from_objects(
    tools,
    index_cls=VectorStoreIndex
)
```

The tools are indexed using their associated information, such as their names and descriptions, allowing us to retrieve tools based on their relevance to a query.

### ObjectRetriever

We retrieve objects from an ObjectIndex using an `ObjectRetriever`.

It calls the underlying retriever and returns the retrieved objects directly, rather than just returning text chunks.

In this example, the retrieved objects are the original query tools.

```python
object_retriever = object_index.as_retriever(
    similarity_top_k=5
)
```

We can then retrieve relevant tools for a query:

```python
relevant_tools = object_retriever.retrieve(
    "Tell me about the evaluation datasets used in MetaGPT and SWE-bench."
)
```

The returned list contains the actual tool objects that can be passed to the agent.

**Important:** The quality of tool retrieval depends on the embedding model and the information used to represent the tools.

## Setting Up the Agent with Tool Retrieval

Instead of passing all available tools directly to the agent, we provide it with a tool retriever.

The agent retrieves the relevant tools for each query and uses only those tools during its reasoning process.

We can also provide an optional system prompt to give the agent additional instructions about how it should reason or format its responses.

```python
agent_worker = FunctionCallingAgentWorker.from_tools(
    tools=[],
    tool_retriever=object_retriever,
    llm=llm,
    system_prompt="Additional instructions for the agent.",
    verbose=True
)

agent = AgentRunner(agent_worker)
```

The exact agent construction depends on the LlamaIndex API version, but the important idea is that the agent receives a tool retriever instead of having to consider the entire tool collection in every interaction.

## Examples

### Comparing Evaluation Datasets

**Query:**

> Tell me about the evaluation datasets used in MetaGPT and compare them against SWE-bench.

The agent retrieves relevant tools for both papers, calls their summary tools, and combines the results to produce a comparison.

### Comparing Different Approaches

**Query:**

> Compare and contrast the approaches used in LongLoRA and LoftQ.

The execution follows these steps:

1. The agent retrieves relevant tools through the ObjectRetriever.
2. It identifies tools associated with LongLoRA and LoftQ.
3. It calls the LongLoRA summary tool to understand its approach.
4. It calls the LoftQ summary tool to understand its approach.
5. It combines both outputs to generate a comparison.

This allows the agent to reason across multiple documents without having all available tools in its context.

## Key Takeaways

- **Multi-Document Agent:** Create query engines and corresponding tools for each document, then expose them to an agent.
- **Tool Explosion:** As the number of documents increases, the number of tools grows, increasing prompt size, cost, latency, and the difficulty of tool selection.
- **Tool Retrieval:** Instead of passing every tool to the LLM, retrieve a small set of relevant tools based on the user's query.
- **ObjectIndex:** Allows Python objects, such as tools, to be indexed using LlamaIndex's indexing abstractions.
- **ObjectRetriever:** Retrieves the original objects rather than just text chunks.
- **Agent with Tool Retrieval:** Uses the retrieved tools to reason, execute operations, and synthesize the final response.

The main idea is that **we apply RAG to the tools themselves**. Instead of retrieving relevant document chunks first, we retrieve the tools capable of accessing the relevant documents. The agent then uses those tools to retrieve information and synthesize the answer.
