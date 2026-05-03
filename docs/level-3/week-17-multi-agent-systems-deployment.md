## Week 17: Multi-Agent Systems & Deployment

### Lesson 48: Multi-Agent Patterns

A single agent has limits — it can get stuck in loops, has a fixed perspective, and can't parallelize work. **Multi-agent systems** use specialized agents that collaborate, like a team of experts where each person has a distinct role.

**Core Multi-Agent Patterns:**

**Orchestrator + Specialists:** One "manager" agent receives the task and delegates sub-tasks to specialist agents. A research report might go: Orchestrator → Research Agent (gathers facts) → Analysis Agent (interprets data) → Writer Agent (produces prose) → Orchestrator (assembles final output).

**Debate Pattern:** Two agents argue opposing positions on a question. A third "judge" agent evaluates both arguments and produces a balanced answer. This reduces bias and catches errors that a single agent would miss.

**Fan-out / Fan-in:** Send the same question to multiple agents in parallel, then aggregate results. Like self-consistency (Lesson 31) but with specialized agents.

**Math Connection (ML3 — Advanced):**

**Parallel speedup:** If 3 agents each take 10 seconds sequentially = 30s total. In parallel = 10s. Speedup = 30/10 = 3×. But **Amdahl's Law** warns: if even 10% of the work must be sequential (orchestration, aggregation), maximum speedup with infinite agents is 1/0.1 = 10×, no matter how many agents you add.

**Agent consensus = ensemble voting:** When agents disagree, use majority vote, weighted vote (more reliable agents get higher weight), or require unanimous agreement. This is the same math as Random Forest voting (Lesson 38) — applied to AI agents instead of decision trees.

```python
# Multi-agent pattern: Research → Analyze → Write
import time

class SpecialistAgent:
    def __init__(self, name, expertise):
        self.name = name
        self.expertise = expertise
    
    def process(self, task):
        """Simulate agent processing (in practice, call LLM API)."""
        return f"[{self.name}]: Processed '{task[:50]}...' using {self.expertise} expertise"

class Orchestrator:
    def __init__(self, agents):
        self.agents = {a.name: a for a in agents}
    
    def execute_pipeline(self, task):
        """Execute a sequential pipeline of agents."""
        print(f"Orchestrator received: '{task}'")
        
        # Step 1: Research
        research = self.agents["Researcher"].process(task)
        print(f"  1. {research}")
        
        # Step 2: Analyze (depends on research)
        analysis = self.agents["Analyst"].process(research)
        print(f"  2. {analysis}")
        
        # Step 3: Write (depends on analysis)
        report = self.agents["Writer"].process(analysis)
        print(f"  3. {report}")
        
        return report

# Create specialist agents
agents = [
    SpecialistAgent("Researcher", "web search and data gathering"),
    SpecialistAgent("Analyst", "data analysis and statistics"),
    SpecialistAgent("Writer", "clear technical writing"),
]

orchestrator = Orchestrator(agents)
orchestrator.execute_pipeline("Analyze the impact of AI on healthcare costs in 2024")

# Parallel execution speedup
print(f"\n=== Speedup from Parallelization ===")
sequential_time = 10 + 10 + 10  # 3 agents × 10s each
parallel_time = 10  # All run simultaneously, take max time
overhead = 2  # Orchestration overhead
actual_parallel = parallel_time + overhead

print(f"Sequential: {sequential_time}s")
print(f"Parallel:   {actual_parallel}s (10s agents + 2s overhead)")
print(f"Speedup:    {sequential_time / actual_parallel:.1f}×")
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Multi-Agent Systems — DeepLearning.AI | Free short course | https://www.deeplearning.ai/short-courses |
| CrewAI — Multi-Agent Framework | Open source tool | https://www.crewai.com |
| AutoGen — Microsoft Multi-Agent | Open source tool | https://microsoft.github.io/autogen |
| Agent Communication — Hugging Face Course | Interactive | https://huggingface.co/learn/agents-course |

---

### Lesson 49: Agent Reliability, Safety & Guardrails

Agents fail in ways that chatbots don't. A chatbot that hallucinates gives you wrong text — annoying but harmless. An agent that hallucinates might call the wrong API, send an email to the wrong person, or delete important data. **Reliability isn't optional when agents take real-world actions.**

**Common Agent Failure Modes:**
- **Infinite loops**: agent keeps calling the same tool repeatedly, never making progress
- **Hallucinated tool calls**: agent invents a tool that doesn't exist, or passes invalid parameters
- **Wrong tool selection**: agent uses web search when it should use the calculator
- **Context overflow**: agent accumulates so much history it exceeds the context window
- **Cost explosion**: agent makes hundreds of expensive API calls on a simple question

**Guardrails — Defense in Depth:**

**Input validation**: check user inputs before they reach the agent. Block obvious injection attempts.
**Output filtering**: scan agent responses for harmful content, PII, or confidential data before showing to user.
**Budget limits**: cap the number of tool calls, total tokens, and total cost per request.
**Human-in-the-loop**: for high-stakes actions (sending emails, making purchases, modifying data), pause and ask for confirmation.
**Logging**: record every step the agent takes so you can diagnose failures.

**Math Connection (ML2 — Algebra & Functions):**

**Error propagation** — the math of compound failure:

If each step has a 95% success rate (pretty good!), the overall success rate for a multi-step agent:

| Steps | Success Rate | Formula |
|---|---|---|
| 1 | 95.0% | 0.95¹ |
| 3 | 85.7% | 0.95³ |
| 5 | 77.4% | 0.95⁵ |
| 10 | 59.9% | 0.95¹⁰ |
| 20 | 35.8% | 0.95²⁰ |

A 20-step agent with 95% per-step reliability **fails 64% of the time**. This is why each step must be as reliable as possible, and why fewer steps is better.

**Cost budgets:** API calls cost money. If each LLM call costs $0.01 and each tool call costs $0.005:
- Simple query (3 LLM calls, 2 tool calls): $0.04
- Complex query (10 LLM calls, 8 tool calls): $0.14
- At 1000 users/day with complex queries: $140/day = $4,200/month

```python
import numpy as np

# Error propagation: why per-step reliability matters
print("=== Error Propagation in Multi-Step Agents ===")
for step_reliability in [0.99, 0.95, 0.90, 0.80]:
    print(f"\nPer-step reliability: {step_reliability:.0%}")
    for n_steps in [1, 3, 5, 10, 20]:
        overall = step_reliability ** n_steps
        print(f"  {n_steps:2d} steps → {overall:.1%} overall success")

# Simple guardrails implementation
class GuardedAgent:
    def __init__(self, max_steps=10, max_cost=1.0):
        self.max_steps = max_steps
        self.max_cost = max_cost
        self.steps_taken = 0
        self.total_cost = 0
        self.log = []
    
    def call_tool(self, tool_name, params, cost_per_call=0.01):
        """Call a tool with guardrails."""
        # Guardrail 1: Step limit
        if self.steps_taken >= self.max_steps:
            self.log.append(f"BLOCKED: step limit ({self.max_steps}) reached")
            return {"error": "Step limit reached", "suggestion": "Simplify the task"}
        
        # Guardrail 2: Cost limit
        if self.total_cost + cost_per_call > self.max_cost:
            self.log.append(f"BLOCKED: cost limit (${self.max_cost}) reached")
            return {"error": "Cost limit reached"}
        
        # Guardrail 3: Loop detection
        recent = [entry for entry in self.log[-3:] if tool_name in entry]
        if len(recent) >= 3:
            self.log.append(f"BLOCKED: loop detected ({tool_name} called 3x in a row)")
            return {"error": "Possible infinite loop detected"}
        
        # Execute
        self.steps_taken += 1
        self.total_cost += cost_per_call
        self.log.append(f"Step {self.steps_taken}: {tool_name}({params}) [${cost_per_call}]")
        return {"status": "success", "result": f"Result from {tool_name}"}
    
    def report(self):
        print(f"Steps: {self.steps_taken}/{self.max_steps}")
        print(f"Cost:  ${self.total_cost:.2f}/${self.max_cost}")
        print(f"Log:   {len(self.log)} entries")
        for entry in self.log:
            print(f"  {entry}")

# Demo
agent = GuardedAgent(max_steps=5, max_cost=0.03)
for i in range(8):  # Try 8 calls, but limit is 5
    result = agent.call_tool("search", f"query_{i}")
agent.report()
```

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Guardrails AI | Open source tool | https://www.guardrailsai.com |
| LLM Safety — OWASP Top 10 | Reference | https://owasp.org/www-project-top-10-for-large-language-model-applications |
| Building Reliable Agents — Anthropic | Blog | https://docs.anthropic.com |
| LangSmith — Agent Observability | Free tier tool | https://smith.langchain.com |

---

### Lesson 50: Deployment — From Notebook to Production

A model in a Jupyter notebook helps nobody. **Deployment** means making your AI accessible to real users through a web interface, API, or application. The good news: modern tools let you go from notebook to deployed app in under 20 lines of code.

**The Two Fastest Paths to Deployment:**

**Gradio** creates interactive web interfaces for ML models. Define inputs (text box, image upload, slider), connect them to your model function, and you have a shareable web app.

**Streamlit** builds data dashboards and apps with pure Python. Great for data visualization + model interaction.

Both can be deployed for free on **Hugging Face Spaces** — your model gets a public URL that anyone can access.

**What Changes in Production:**

| Notebook | Production |
|---|---|
| One user (you) | Hundreds/thousands of users |
| Errors → fix and rerun | Errors → users see failures |
| No cost concern | Every API call costs money |
| No latency concern | Users expect < 3 second response |
| No monitoring | Need logs, metrics, alerts |

**Math Connection (ML2 — Algebra & Functions):**

**Latency budget:** If total response must be < 3 seconds:
- Embedding: 0.5s
- Vector search: 0.3s
- LLM generation: 1.5s
- Network overhead: 0.3s
- Remaining: 3.0 - 0.5 - 0.3 - 1.5 - 0.3 = **0.4s** for everything else

This is **constraint management** — allocating a fixed budget across components.

**Token economics:** LLMs charge per token. At $0.01 per 1K tokens with an average request of 700 tokens:
- Cost per request: $0.007
- 1,000 users/day: $7/day
- 10,000 users/day: $70/day = $2,100/month

```python
# Gradio app in ~15 lines (deploy on Hugging Face Spaces for free)
# import gradio as gr
# 
# def classify_sentiment(text):
#     """Simple sentiment classifier (replace with your model)."""
#     positive_words = {'good', 'great', 'love', 'excellent', 'amazing', 'wonderful'}
#     negative_words = {'bad', 'terrible', 'hate', 'awful', 'horrible', 'worst'}
#     words = set(text.lower().split())
#     pos = len(words & positive_words)
#     neg = len(words & negative_words)
#     if pos > neg: return f"Positive (score: {pos}/{pos+neg})"
#     elif neg > pos: return f"Negative (score: {neg}/{pos+neg})"
#     else: return "Neutral"
# 
# demo = gr.Interface(
#     fn=classify_sentiment,
#     inputs=gr.Textbox(label="Enter text"),
#     outputs=gr.Textbox(label="Sentiment"),
#     title="Sentiment Analyzer",
#     description="Enter text to analyze its sentiment."
# )
# demo.launch()  # Opens in browser!

# Cost calculator for production planning
def estimate_monthly_cost(tokens_per_request, requests_per_day, cost_per_1k_tokens):
    """Estimate monthly API costs."""
    cost_per_request = (tokens_per_request / 1000) * cost_per_1k_tokens
    daily_cost = cost_per_request * requests_per_day
    monthly_cost = daily_cost * 30
    return {
        "per_request": cost_per_request,
        "daily": daily_cost,
        "monthly": monthly_cost,
    }

print("=== Production Cost Estimates ===\n")
scenarios = [
    ("Small app (100 users/day)", 700, 100, 0.01),
    ("Medium app (1K users/day)", 700, 1000, 0.01),
    ("Large app (10K users/day)", 700, 10000, 0.01),
    ("Large + RAG (10K users/day)", 3000, 10000, 0.01),
]

for name, tokens, requests, cost in scenarios:
    est = estimate_monthly_cost(tokens, requests, cost)
    print(f"{name}:")
    print(f"  ${est['per_request']:.4f}/request → ${est['daily']:.0f}/day → ${est['monthly']:,.0f}/month\n")
```

**Week 17 Project — Level 3 Final:** Complete production AI system:
1. A multi-agent system OR a fine-tuned model with a polished UI
2. Deployed on Hugging Face Spaces or similar free hosting
3. Model card or system card with full documentation
4. Safety analysis: guardrails implemented, failure modes documented
5. Demo video (3-5 minutes) showing the system in action
6. Present to the group with live Q&A

**Free Resources:**

| Resource | Type | Link |
|---|---|---|
| Gradio — Getting Started | Documentation | https://www.gradio.app/guides/quickstart |
| Streamlit — Build Data Apps | Documentation | https://docs.streamlit.io |
| Hugging Face Spaces | Free hosting | https://huggingface.co/spaces |
| Model Cards — Hugging Face | Guide | https://huggingface.co/docs/hub/model-cards |
| MLOps Zoomcamp (free) | Full course | https://github.com/DataTalksClub/mlops-zoomcamp |

---

