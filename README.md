# QuestBunny Research Harness

A small, local AI research agent for learning how agents work and trying out the research workflow intended for QuestBunny. It is an experiment, separate from the QuestBunny app.

**Current stage (Milestone 2):** one agent with two tools. You give it a query; the model searches the web, reads the most promising pages, may follow links on them to deeper sources, and answers with the source of each discovery. The terminal shows each step and the research trail.

## Setup

You need Python 3.11 or newer. Run these in PowerShell from the project folder.

1. Create the virtual environment, if `.venv` does not exist yet:

   ```powershell
   python -m venv .venv
   ```

2. Install the dependencies:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install "deepagents==0.7.53" "langchain-google-genai==4.6.0" "python-dotenv>=1.2,<2" "httpx2>=2.18,<3" "pytest>=9,<10"
   ```

3. For live runs only, create your settings file and add a Gemini API key from [Google AI Studio](https://aistudio.google.com/api-keys) and a Tavily API key from [app.tavily.com](https://app.tavily.com):

   ```powershell
   Copy-Item .env.example .env
   ```

| Variable | Required | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | For live runs | Your Gemini API key |
| `TAVILY_API_KEY` | For web search | General web search. Free tier: 1,000 credits a month |
| `MARGINALIA_API_KEY` | No | Small-web search. Blank uses Marginalia's shared public key, which is often rate-limited. Results are licensed for non-commercial use only |
| `QUESTBUNNY_MODEL` | No | Defaults to `google_genai:gemini-3.6-flash`. Must start with `google_genai:` |

`.env` is ignored by Git. Never put a real key in `.env.example`. On Gemini's free tier, Google may use your content to improve its products, and search queries are sent to Tavily and Marginalia, so do not send private information.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The tests use a scripted fake model, fake search results and a fake web. They need no API key, make no API calls and block any real network or DNS access.

## Run the harness

This calls Gemini, Tavily and Marginalia and reads real web pages, so it needs keys and uses your quota:

```powershell
.\.venv\Scripts\python.exe -m questbunny_harness "Find something surprising about octopuses"
```

The output shows the task, each tool request with its arguments, each tool result and the final answer. Each step shows how long it took, and any Gemini retries are shown as `RETRY` steps. Every run ends with the research trail (each search and page read, and where each read URL was found) and a summary of times and retries. The model's private reasoning is not shown.

Exit codes: `0` answered, `1` the run failed or was stopped, `2` bad input or settings.

## Architecture

```text
your query
   |
__main__.py ---> config.py        checks the model name and API key
   |
   +-----------> trail.py         a new ResearchTrail for this run
   |
   +-----------> agent.py         builds the agent with the trail's two tools
   |                |
   |                +-- search_web --> trail --> web_search.py --> Tavily (general web)
   |                |                                          --> Tavily (seed sites only)
   |                |                                          --> Marginalia (small web)
   |                +-- read_page ---> trail --> page_reader.py --> the page itself
   |
   +-----------> trace.py         runs the agent, prints each step, the trail and a summary
```

| File | Responsibility |
|---|---|
| `questbunny_harness/__main__.py` | Command line |
| `questbunny_harness/config.py` | Loads and checks settings |
| `questbunny_harness/agent.py` | The only file that configures DeepAgents |
| `questbunny_harness/prompts.py` | The model's instructions |
| `questbunny_harness/trail.py` | Per-run leads, search and read limits, the record of each step, and the two tools |
| `questbunny_harness/web_search.py` | Tavily and Marginalia searches, merged and de-duplicated |
| `questbunny_harness/page_reader.py` | Safe page fetching and text extraction |
| `questbunny_harness/trace.py` | Runs the agent and prints the steps |
| `questbunny_harness/tools.py`, `data/sources.json` | Milestone 1's curated search, kept for reference but no longer given to the agent |
| `tests/` | Tests, the fake model and the fake research trail |

DeepAgents runs the loop: the model either requests tools or answers. If it requests tools, the harness runs them, adds the results to the conversation and calls the model again. Each run stops after 8 model calls. Each call to Gemini has a 120-second timeout and is tried at most twice.

DeepAgents normally adds file tools and a subagent. `agent.py` turns these off, so the model sees only `search_web` and `read_page`.

### Research limits and safety

- **Per run:** at most 4 searches (each 1 Tavily credit, or 2 with seed sites) and 3 page reads. Failed searches and reads that reached the site count; reads blocked before any request (safety checks, robots.txt) do not.
- **Leads:** only URLs that appeared in search results or as links on a page read in this run can be read.
- **Page safety:** http/https on ports 80 and 443 only, no raw IP addresses, every address must be public, every redirect is checked again (at most 5), robots.txt is respected, downloads stop at 2 MB, HTML and plain text only, text cut at 12,000 characters.
- **Untrusted text:** page and search text is marked as information, never instructions, and the prompt tells the model to ignore instructions inside it.
- **Known limitation:** a site that changes its DNS answer between the address check and the connection (DNS rebinding) could slip past the private-network check.

## Limits

- No seed sites are configured yet, so wide searches use the general web and Marginalia only.
- PDFs and pages that need JavaScript can't be read.
- Discoveries are written as plain text: there is no structured output, quote checking or duplicate removal yet.
- There is no memory between runs.
