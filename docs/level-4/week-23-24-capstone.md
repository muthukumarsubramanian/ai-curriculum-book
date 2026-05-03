## Week 23–24: Capstone

The capstone is where you prove mastery — not by answering test questions, but by building something real. Over two weeks, you will scope, build, document, and present a project that draws on skills from at least three levels of this curriculum. The capstone mirrors how AI work happens in the real world: identify a problem, choose the right tools, build a solution, evaluate it honestly, and communicate your results clearly.

### Structure

**Week 23: Build**

Each individual or team scopes a project that touches at least 3 levels of the curriculum. The project must solve a genuine problem or serve a real audience — not just demonstrate a technique. Daily check-ins with a mentor or peer keep the project on track and force early confrontation with blockers. By the end of Week 23, you should have a working prototype, even if rough.

The build phase should follow this arc:
1. **Day 1–2**: Problem definition, data sourcing, architecture design. Write a one-page project plan.
2. **Day 3–4**: Core implementation. Get the pipeline working end-to-end, even with placeholder components.
3. **Day 5–7**: Refinement, evaluation, edge cases. Write documentation and prepare the math report.

**Week 24: Present**

Each participant delivers a 10-minute presentation followed by 5 minutes of Q&A. Presentations are judged on five dimensions: technical depth, real-world relevance, safety thinking, mathematical understanding, and presentation quality. External judges — AI engineers, researchers, educators, or founders — provide industry-caliber feedback.

### Capstone Project Ideas by Level Focus

| Focus | Project Idea |
|---|---|
| Explorer + Creator | AI-assisted study tool that uses prompting + domain data to help learners master a subject |
| Creator + Innovator | Full pipeline: domain dataset → EDA → fine-tuned model → deployed app with Gradio UI |
| Innovator | Autonomous research agent with RAG, multiple tools, and safety guardrails |
| Innovator + Researcher | Recommendation system with explainable AI — users can see why items were recommended |
| Researcher | Implement and train a transformer from scratch, generate text, explain every component |
| Multi-level | AI tutoring agent with fine-tuned domain knowledge, RAG for textbook content, safety guardrails, and an attention visualization dashboard |

### Capstone Requirements

Every capstone must include all six deliverables. These are not optional — they mirror the artifacts expected of professional AI work.

1. **Working demo**: A live, deployed, usable application. Not a notebook — something a non-technical person could interact with. Gradio, Streamlit, or a web app.

2. **Technical documentation**: A model card (for ML models) or system card (for agent-based systems). Document what data was used, what the model can and cannot do, known failure modes, and performance metrics. See Google's Model Card framework or Anthropic's system card examples.

3. **Math report**: Identify at least 3 mathematical concepts from the curriculum and explain how they appear in your project. For example: "My recommendation system uses cosine similarity (Lesson 51) between user embedding vectors, computed via matrix factorization (Lesson 52) of the ratings matrix, with regularization (Lesson 35) to prevent overfitting."

4. **Ethics analysis**: Who benefits from this system? Who could be harmed? What biases might exist in the training data? What safeguards are in place? What would you do differently with more time? Honest self-assessment is valued over perfection.

5. **Presentation**: 10 minutes, clear narrative arc (problem → approach → demo → results → limitations → future work), live demonstration. Practice at least twice before presenting.

6. **Code repository**: Clean, commented code on GitHub. Include a README with setup instructions, a requirements.txt or environment file, and example usage. Another person should be able to clone your repo and run your project.

---

