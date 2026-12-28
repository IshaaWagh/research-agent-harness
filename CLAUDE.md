# QuestBunny Research Harness

## Purpose

A local AI research-agent harness, built to understand agent architecture and to experiment with the research workflow intended for QuestBunny.

This is a separate experimental project. It is **not** the QuestBunny frontend or production application.

## Product intent

The product is curiosity-driven exploration, not a conventional question-answering chatbot. Prioritize unusual phenomena, surprising connections, niche details, fascinating stories and unanswered questions over generic definitions.

## Research workflow

1. Accept a user's topic or query.
2. Identify relevant tags and search intent.
3. Search the web and retrieve relevant pages.
4. Use a **content strategy** prompt to decide what kinds of interesting discoveries to look for.
5. Use **content discovery** to find evidence-backed, fascinating details in the retrieved sources.
6. Validate findings, remove duplicates and preserve source provenance.
7. Produce structured discoveries.
8. Map discoveries to UI primitives, without coupling the research engine to a frontend framework.

## Working agreement

- Before implementation, explain the proposed approach and wait for approval.
- Do not make large changes without explaining them first.
- Do not commit or push without explicit approval.

For every milestone, explain:

1. What we are building.
2. Why it is needed.
3. How it works.
4. Which DeepAgents capabilities are being used.
5. How to run and test it.

## Engineering principles

**Approach**
- Use Python for the initial prototype.
- Study and use the DeepAgents Python SDK as the primary framework reference.
- Verify current APIs and provider compatibility before implementation.
- Build incrementally; do not generate the entire application at once.
- Explain architectural decisions and important code.

**Architecture**
- Start with one agent; do not introduce subagents without a demonstrated need.
- Keep research logic, tools, prompts, state and output schemas modular.
- Do not introduce a frontend until the research pipeline works.

**Data quality**
- Preserve source URLs and evidence for factual discoveries.
- Validate model output with structured schemas.

**Safety and testing**
- Keep API keys in environment variables.
- Never commit secrets.
- Add tests for important components.
