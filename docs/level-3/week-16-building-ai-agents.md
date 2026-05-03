## Week 16: Building AI Agents

### Lesson 45: What Is an Agent?

A chatbot **responds** to what you say. An agent **pursues goals autonomously**. Ask ChatGPT "what's the weather?" and it says "I can't check the weather." Give an agent the same question with a weather API tool, and it will call the API, get the forecast, and present it to you. The difference: agents can **take actions in the world**.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 320" xmlns="http://www.w3.org/2000/svg" style="max-width: 560px;">
  <defs>
    <style>
      .al-label { font-family: Inter, sans-serif; font-size: 13px; fill: white; font-weight: 600; }
      .al-text { font-family: Inter, sans-serif; font-size: 12px; fill: #1f2937; }
      .al-arrow { stroke: #d1d5db; stroke-width: 2; fill: none; }
      .al-arc { stroke: #d1d5db; stroke-width: 2.5; fill: none; }
      @media (prefers-color-scheme: dark) {
        .al-text { fill: #c9d1d9; }
      }
    </style>
  </defs>

  <!-- Center environment box -->
  <rect x="200" y="140" width="160" height="80" rx="6" fill="#fef3c7" stroke="#f59e0b" stroke-width="2"/>
  <text x="280" y="175" text-anchor="middle" class="al-label" fill="currentColor">Environment</text>
  <text x="280" y="195" text-anchor="middle" style="font-family: Inter, sans-serif; font-size: 10px; fill: currentColor;">State & Feedback</text>

  <!-- Observe (Top) - Blue -->
  <circle cx="280" cy="60" r="45" fill="#eff6ff" stroke="#3b82f6" stroke-width="2"/>
  <text x="280" y="68" text-anchor="middle" class="al-label" fill="#3b82f6">👁</text>
  <text x="280" y="115" text-anchor="middle" class="al-text" font-weight="600">Observe</text>

  <!-- Think (Right) - Purple -->
  <circle cx="450" cy="180" r="45" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="2"/>
  <text x="450" y="188" text-anchor="middle" class="al-label" fill="#8b5cf6">🧠</text>
  <text x="450" y="240" text-anchor="middle" class="al-text" font-weight="600">Think</text>

  <!-- Act (Bottom) - Green -->
  <circle cx="280" cy="300" r="45" fill="#f0fdf4" stroke="#10b981" stroke-width="2"/>
  <text x="280" y="308" text-anchor="middle" class="al-label" fill="#10b981">⚙</text>
  <text x="280" y="355" text-anchor="middle" class="al-text" font-weight="600">Act</text>

  <!-- Arrows connecting the loop -->
  <!-- Observe to Think -->
  <path d="M 320 85 Q 385 120 410 155" class="al-arrow" marker-end="url(#arrowhead-al)"/>

  <!-- Think to Act -->
  <path d="M 410 210 Q 385 255 320 280" class="al-arrow" marker-end="url(#arrowhead-al)"/>

  <!-- Act to Environment -->
  <path d="M 280 255 L 280 220" class="al-arrow" marker-end="url(#arrowhead-al)"/>

  <!-- Environment to Observe -->
  <path d="M 280 140 L 280 105" class="al-arrow" marker-end="url(#arrowhead-al)"/>

  <!-- Title -->
  <text x="280" y="30" text-anchor="middle" style="font-family: Inter, sans-serif; font-size: 13px; fill: currentColor; font-weight: 600;">Agent Loop</text>

  <defs>
    <marker id="arrowhead-al" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <polygon points="0 0, 10 3, 0 6" fill="#d1d5db"/>
    </marker>
  </defs>
</svg>
<div class="diagram-caption">Figure: Figure: Agent Loop - Observe-Think-Act Cycle</div>
</div>

**The Agent Loop: Sense → Plan → Act → Observe**

1. **Sense**: receive input (user question, new data, event trigger)
2. **Plan**: the LLM reasons about what to do next (which tool to call, what to search for)
3. **Act**: execute the chosen action (API call, web search, code execution)
4. **Observe**: examine the result and decide whether the goal is met, or loop back to step 2

**Two Major Agent Architectures:**

**ReAct (Reason + Act):** The agent alternates between reasoning ("I need to search for the population of Tokyo") and acting (calls search tool). After observing the result, it reasons again ("Now I need to compare with New York..."). This creates a flexible, adaptive loop.

**Plan-and-Execute:** The agent creates a complete plan upfront ("Step 1: search Tokyo population. Step 2: search NYC population. Step 3: compare."), then executes all steps. More predictable but less adaptive to unexpected results.

**Math Connection (ML2 — Algebra & Functions):**

**Agents as functions with state:** A simple function y = f(x) has no memory — same input always gives the same output. An agent is more like yₙ = f(xₙ, memory). The output depends on both the current input AND everything that came before. This is the difference between a **stateless function** and a **stateful system**.

```python
# Simple ReAct agent loop (conceptual)
class SimpleAgent:
    def __init__(self, tools):
        self.tools = tools
        self.memory = []  # Conversation history
    
    def think(self, observation):
        """Simulate LLM reasoning (in practice, call Claude/GPT API)."""
        self.memory.append(f"Observation: {observation}")
        
        # Simple rule-based reasoning (LLM would do this in practice)
        if "temperature" in observation.lower() or "weather" in observation.lower():
            return "action", "get_weather", {"city": "Tokyo"}
        elif "population" in observation.lower():
            return "action", "search", {"query": observation}
        else:
            return "answer", observation, {}
    
    def run(self, question, max_steps=5):
        """ReAct loop: think → act → observe → repeat."""
        print(f"Question: {question}")
        observation = question
        
        for step in range(max_steps):
            action_type, action, params = self.think(observation)
            
            if action_type == "answer":
                print(f"  Step {step+1}: Final answer: {action}")
                return action
            
            print(f"  Step {step+1}: Action={action}({params})")
            
            # Execute tool
            if action in self.tools:
                observation = self.tools[action](params)
                print(f"           Result: {observation}")
            else:
                observation = f"Error: tool '{action}' not found"
        
        return "Could not find answer within step limit"

# Define tools
tools = {
    "get_weather": lambda p: f"Tokyo: 22°C, sunny",
    "search": lambda p: f"Tokyo population: 13.96 million (2023)",
}

agent = SimpleAgent(tools)
agent.run("What's the weather in Tokyo?")
print()
agent.run("What's the population of Tokyo?")
```

**The key insight:** The LLM is the "brain" that decides which tool to use and when. The tools are the "hands" that interact with the world. Together, they can solve problems that neither could alone.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| AI Agents Explained — DeepLearning.AI | Free short course | https://www.deeplearning.ai/short-courses |
| Hugging Face Agents Course | Interactive course | https://huggingface.co/learn/agents-course |
| What are AI Agents? — IBM | Video (10 min) | https://www.youtube.com/watch?v=F8NKVhkZZWI |
| ReAct Paper Explained | Video (15 min) | https://www.youtube.com/watch?v=Eug2clsLtFs |
| Anthropic Claude API — Tool Use | Documentation | https://docs.anthropic.com |

---

### Lesson 46: Tool Use & APIs

An LLM by itself can only generate text. But give it **tools** — web search, code execution, database queries, external APIs — and it becomes something far more powerful. Tool use is what transforms a language model into an agent that can act in the world.

**How Function Calling Works:**

You define tools by their **name**, **description**, and **parameters** (in JSON Schema). The LLM reads these descriptions and decides when to call which tool:

```
Tool: get_weather
Description: "Get current weather for a city"
Parameters: {"city": "string (required)", "units": "string, 'celsius' or 'fahrenheit'"}
```

**The description IS the prompt.** If your tool description is vague or misleading, the agent will use it incorrectly. Writing good tool descriptions is prompt engineering for function calls.

**APIs — The Universal Interface:**

An API (Application Programming Interface) is how programs talk to each other. A REST API works like a restaurant:
1. You send a **request** (your order): "GET /weather?city=Tokyo"
2. The server processes it
3. You get a **response** (your food): {"temperature": 22, "condition": "sunny"}

All responses are in **JSON** — JavaScript Object Notation — a universal format for structured data.

**Math Connection (ML3 — Advanced):**

**Tool chaining as function composition:** An agent solving "What's the GDP per capita of the country with the tallest building?" must chain tools:

1. search("tallest building in the world") → "Burj Khalifa, Dubai, UAE"
2. search("UAE GDP") → "$421 billion"
3. search("UAE population") → "9.4 million"
4. calculate(421_000_000_000 / 9_400_000) → "$44,787 per capita"

This is exactly function composition: f₄(f₃(f₂(f₁(input)))). Each step's output feeds the next step's input.

```python
import json

# Define tools as Python functions with metadata
def get_weather(city, units="celsius"):
    """Get current weather for a city."""
    # In production, this would call a real weather API
    weather_data = {
        "Tokyo": {"temp": 22, "condition": "sunny"},
        "London": {"temp": 12, "condition": "rainy"},
        "New York": {"temp": 18, "condition": "cloudy"},
    }
    data = weather_data.get(city, {"temp": 0, "condition": "unknown"})
    return json.dumps(data)

def calculate(expression):
    """Evaluate a mathematical expression safely."""
    # In production, use a sandboxed evaluator
    allowed_chars = set('0123456789+-*/.(). ')
    if all(c in allowed_chars for c in expression):
        return str(eval(expression))
    return "Error: invalid expression"

def search(query):
    """Search for information (simulated)."""
    knowledge = {
        "tallest building": "Burj Khalifa in Dubai, UAE (828m)",
        "UAE GDP": "GDP: $421 billion USD (2023)",
        "UAE population": "Population: 9.4 million (2023)",
    }
    for key, value in knowledge.items():
        if key in query.lower():
            return value
    return "No results found"

# Tool definitions (what the LLM sees)
tool_definitions = [
    {
        "name": "get_weather",
        "description": "Get current weather for a city. Returns temperature and condition.",
        "parameters": {
            "city": {"type": "string", "description": "City name", "required": True},
            "units": {"type": "string", "description": "celsius or fahrenheit", "default": "celsius"}
        }
    },
    {
        "name": "calculate",
        "description": "Evaluate a math expression. Use for arithmetic operations.",
        "parameters": {
            "expression": {"type": "string", "description": "Math expression like '421000000000 / 9400000'"}
        }
    },
    {
        "name": "search",
        "description": "Search for factual information.",
        "parameters": {
            "query": {"type": "string", "description": "Search query"}
        }
    }
]

# Simulate an agent solving a multi-step question
print("=== Agent solving: 'GDP per capita of country with tallest building?' ===\n")

tools = {"get_weather": get_weather, "calculate": calculate, "search": search}

steps = [
    ("search", {"query": "tallest building in the world"}),
    ("search", {"query": "UAE GDP"}),
    ("search", {"query": "UAE population"}),
    ("calculate", {"expression": "421000000000 / 9400000"}),
]

for i, (tool_name, params) in enumerate(steps):
    result = tools[tool_name](**params)
    print(f"  Step {i+1}: {tool_name}({params})")
    print(f"          → {result}")

print(f"\n  Final answer: The GDP per capita of UAE (home of Burj Khalifa) is ~$44,787")

# In practice with Claude API:
# import anthropic
# client = anthropic.Anthropic()
# response = client.messages.create(
#     model="claude-sonnet-4-6",
#     max_tokens=1024,
#     tools=tool_definitions,
#     messages=[{"role": "user", "content": "What's the weather in Tokyo?"}]
# )
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Anthropic Claude API — Getting Started | Documentation | https://docs.anthropic.com |
| OpenAI Function Calling Guide | Documentation | https://platform.openai.com/docs/guides/function-calling |
| LangChain — Build AI Agents | Documentation | https://python.langchain.com/docs/tutorials |
| LlamaIndex — RAG Framework | Documentation | https://docs.llamaindex.ai |
| API Basics — freeCodeCamp | Video (2 hrs) | https://www.youtube.com/watch?v=GZvSYJDk-us |
| Building AI Agents — DeepLearning.AI | Free short courses | https://www.deeplearning.ai/short-courses |

---

### Lesson 47: Memory & RAG (Retrieval-Augmented Generation)

LLMs have a fundamental limitation: their knowledge is frozen at training time, and they can't access your private documents. **RAG (Retrieval-Augmented Generation)** solves both problems by retrieving relevant information from external sources and injecting it into the prompt before generating a response.


<div class="diagram-wrapper" markdown="0">
<svg viewBox="0 0 560 260" xmlns="http://www.w3.org/2000/svg" style="max-width: 560px;">
  <defs>
    <style>
      .rag-label { font-family: Inter, sans-serif; font-size: 12px; fill: white; font-weight: 600; }
      .rag-text { font-family: Inter, sans-serif; font-size: 11px; fill: #1f2937; }
      .rag-title { font-family: Inter, sans-serif; font-size: 13px; fill: #1f2937; font-weight: 600; }
      .rag-arrow { stroke: #d1d5db; stroke-width: 2; fill: none; }
      @media (prefers-color-scheme: dark) {
        .rag-text { fill: #c9d1d9;         .rag-title { fill: #c9d1d9; }
      }
        .rag-title { fill: #c9d1d9; }
      }
    </style>
  </defs>

  <!-- User Query -->
  <rect x="20" y="50" width="70" height="50" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="2"/>
  <text x="55" y="72" text-anchor="middle" class="rag-label" fill="#3b82f6">🔍</text>
  <text x="55" y="95" text-anchor="middle" class="rag-text" font-size="10" font-weight="600">User</text>
  <text x="55" y="108" text-anchor="middle" class="rag-text" font-size="10" font-weight="600">Query</text>

  <!-- Arrow -->
  <path d="M 90 75 L 130 75" class="rag-arrow" marker-end="url(#arrowhead-rag)"/>

  <!-- Retriever -->
  <rect x="130" y="50" width="80" height="50" rx="6" fill="#fef3c7" stroke="#f59e0b" stroke-width="2"/>
  <text x="170" y="72" text-anchor="middle" class="rag-label" fill="currentColor">Retriever</text>
  <text x="170" y="89" text-anchor="middle" class="rag-text" font-size="9">Search</text>

  <!-- Arrow down to Document Store -->
  <path d="M 170 100 L 170 140" class="rag-arrow" marker-end="url(#arrowhead-rag)"/>

  <!-- Document Store (Database cylinder) -->
  <rect x="130" y="140" width="80" height="35" rx="4" fill="#f0fdf4" stroke="#10b981" stroke-width="2"/>
  <ellipse cx="170" cy="140" rx="40" ry="10" fill="#10b981" opacity="0.8"/>
  <text x="170" y="162" text-anchor="middle" class="rag-label" fill="currentColor">Docs</text>

  <!-- Arrow right from Retriever -->
  <path d="M 210 75 L 250 75" class="rag-arrow" marker-end="url(#arrowhead-rag)"/>

  <!-- Retrieved Context -->
  <rect x="250" y="50" width="85" height="50" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="2"/>
  <text x="292" y="65" text-anchor="middle" class="rag-text" font-size="10" font-weight="600">Retrieved</text>
  <text x="292" y="80" text-anchor="middle" class="rag-text" font-size="10" font-weight="600">Context</text>

  <!-- Augmentation step -->
  <g>
    <!-- Query + Context merge -->
    <rect x="250" y="110" width="85" height="50" rx="6" fill="#fef3c7" stroke="#f59e0b" stroke-width="2"/>
    <text x="292" y="125" text-anchor="middle" class="rag-text" font-size="9" font-weight="600">Augmented</text>
    <text x="292" y="140" text-anchor="middle" class="rag-text" font-size="9" font-weight="600">Query +</text>
    <text x="292" y="153" text-anchor="middle" class="rag-text" font-size="9" font-weight="600">Context</text>
  </g>

  <!-- Query comes down and merges -->
  <path d="M 55 100 L 55 130 L 250 130" class="rag-arrow" marker-end="url(#arrowhead-rag)"/>
  <text x="140" y="125" class="rag-text" font-size="8" fill="#64748b">+</text>

  <!-- Arrow to LLM -->
  <path d="M 335 135 L 395 135" class="rag-arrow" marker-end="url(#arrowhead-rag)"/>

  <!-- LLM -->
  <rect x="395" y="110" width="80" height="50" rx="6" fill="#f0fdf4" stroke="#10b981" stroke-width="2"/>
  <text x="435" y="130" text-anchor="middle" class="rag-label" fill="#10b981">LLM</text>
  <text x="435" y="148" text-anchor="middle" class="rag-text" font-size="9">Reasoning</text>

  <!-- Arrow to Response -->
  <path d="M 475 135 L 515 135" class="rag-arrow" marker-end="url(#arrowhead-rag)"/>

  <!-- Response -->
  <rect x="515" y="110" width="25" height="50" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-width="2"/>
  <text x="527" y="140" text-anchor="middle" class="rag-text" font-size="10" font-weight="600">📄</text>

  <!-- Title -->
  <text x="280" y="30" text-anchor="middle" class="rag-title">RAG (Retrieval-Augmented Generation) Architecture</text>

  <!-- Legend -->
  <text x="20" y="220" class="rag-text" font-size="10">Flow: Query → Retriever → Document Store → Context + Query → LLM → Response</text>

  <defs>
    <marker id="arrowhead-rag" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">
      <polygon points="0 0, 10 3, 0 6" fill="#d1d5db"/>
    </marker>
  </defs>
</svg>
<div class="diagram-caption">Figure: Figure: RAG Architecture - Augmenting LLM with Retrieved Context</div>
</div>

**How RAG Works — The Pipeline:**

1. **Preparation (offline)**: Split your documents into chunks → Convert each chunk into a vector embedding → Store embeddings in a vector database
2. **Query time**: Convert the user's question into a vector → Search the vector database for the most similar chunks → Inject the top results into the prompt → Generate a response

The magic: the LLM now answers based on **your** data, not just its training data. A RAG chatbot for your company can answer questions about internal policies, product docs, or research papers — information the LLM was never trained on.

**Vector Databases** (Chroma, FAISS, Pinecone) are specialized databases optimized for storing and searching high-dimensional vectors. Unlike SQL databases that search by exact match, vector databases find items by **similarity** — "what's closest to this query in meaning?"

**Math Connection (ML3 — Advanced):**

**Embedding similarity search** is cosine similarity at scale. Your question is embedded into a 1536-dimensional vector (typical for OpenAI embeddings). The database finds the document chunks whose vectors have the highest cosine similarity to your question vector.

**Approximate Nearest Neighbor (ANN):** Exact search over millions of vectors is O(n) — too slow. ANN algorithms like HNSW (Hierarchical Navigable Small World) create graph structures that enable ~O(log n) search. The tradeoff: you might miss the absolute best match, but you find a very good match 100x faster.

**Chunking math:** A 50-page PDF might be 50,000 tokens. The LLM context window might be 8,000 tokens. You must split the document into chunks (e.g., 500 tokens each with 50-token overlap). That gives you ~110 chunks. At query time, you retrieve the 3-5 most relevant chunks (~1,500-2,500 tokens), leaving room for the question and the model's response.

```python
import numpy as np

# RAG from scratch (simplified)

# Step 1: "Documents" — our knowledge base
documents = [
    "Python was created by Guido van Rossum and first released in 1991.",
    "Machine learning is a subset of AI that learns patterns from data.",
    "Neural networks are inspired by biological neurons in the brain.",
    "The Transformer architecture was introduced in the 'Attention Is All You Need' paper in 2017.",
    "Gradient descent optimizes neural networks by following the negative gradient of the loss.",
    "RAG combines retrieval with generation to ground LLM responses in external data.",
    "Vector databases store embeddings for fast similarity search.",
    "BERT is a bidirectional transformer model pretrained on masked language modeling.",
]

# Step 2: Create simple embeddings (in practice, use an embedding model)
def simple_embed(text):
    """Create a simple bag-of-words embedding (real systems use neural embeddings)."""
    # Build vocabulary from all documents
    words = set()
    for doc in documents:
        words.update(doc.lower().split())
    vocab = sorted(words)
    
    # Count word occurrences
    vec = np.zeros(len(vocab))
    for word in text.lower().split():
        if word in vocab:
            vec[vocab.index(word)] = 1
    
    # Normalize
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

# Step 3: Embed all documents (done once, stored in vector DB)
doc_embeddings = [simple_embed(doc) for doc in documents]

# Step 4: Query — find most relevant documents
def retrieve(query, top_k=3):
    """Retrieve most relevant documents for a query."""
    query_vec = simple_embed(query)
    
    # Compute cosine similarity with all documents
    similarities = []
    for i, doc_vec in enumerate(doc_embeddings):
        sim = np.dot(query_vec, doc_vec)
        similarities.append((i, sim))
    
    # Sort by similarity, return top k
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]

# Step 5: RAG pipeline
def rag_answer(question):
    """Simple RAG: retrieve then 'generate' (simulated)."""
    print(f"\nQuestion: {question}")
    
    results = retrieve(question, top_k=3)
    print(f"Retrieved documents:")
    for idx, sim in results:
        print(f"  [{sim:.3f}] {documents[idx][:80]}...")
    
    # In practice, you'd send these to an LLM:
    # prompt = f"Based on these documents:\n{context}\n\nAnswer: {question}"
    # response = llm.generate(prompt)

# Test it
rag_answer("What is a neural network?")
rag_answer("When was the Transformer invented?")
rag_answer("How does gradient descent work?")
```

**Week 16 Project:** Build a domain-specific AI agent:
1. An LLM-powered agent with at least 3 tools (web search, code execution, domain-specific API)
2. RAG integration: the agent can answer questions about your domain documents
3. Memory: the agent remembers previous interactions
4. Test with 10 complex multi-step questions. Document success rate and failure modes.

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| RAG — LangChain Tutorial | Tutorial | https://python.langchain.com/docs/tutorials/rag |
| Vector Databases Explained — Fireship | Video (8 min) | https://www.youtube.com/watch?v=klTvEwg3oJ4 |
| Building RAG — DeepLearning.AI | Free short course | https://www.deeplearning.ai/short-courses/building-evaluating-advanced-rag |
| ChromaDB — Getting Started | Open source tool | https://www.trychroma.com |
| FAISS — Facebook AI Similarity Search | Open source tool | https://github.com/facebookresearch/faiss |
| Embeddings — OpenAI Guide | Documentation | https://platform.openai.com/docs/guides/embeddings |

---

