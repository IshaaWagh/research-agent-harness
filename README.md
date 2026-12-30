# QuestBunny Research Harness

A small, local AI research agent for learning how agents work and trying out the research workflow intended for QuestBunny. It is an experiment, separate from the QuestBunny app.

**Current stage (research engine, Step 1):** one agent with four tools. You give it a query; the model searches the web, reads the most promising pages, may follow links to deeper sources, **records discoveries** (each checked against the source text at once) and **finishes with a narrative outline** that arranges those discoveries into a path for a reader. The application, not the model, owns the discoveries, the evidence checks, the outline validation and the final result. The terminal shows each step, and each run is saved as JSON.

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

The output shows the task, each tool request with its arguments, each tool result, and at the end the **result**, the research trail and a summary of times and retries. Each step shows how long it took, and Gemini retries are shown as `RETRY` steps. The model's private reasoning is not shown.

### The result

The result is built by the application from its own state, never copied from the model's reply. It has a `status`:

| Status | Meaning | Exit code |
|---|---|---|
| `complete` | The model finished with an outline that passed validation | 0 |
| `degraded` | The outline still failed validation after 2 corrections. It is returned as submitted, with `validationErrors`, nothing dropped | 1 |
| `insufficient_evidence` | The model said so, or fewer than 2 supported discoveries remained | 1 |
| `partial` | The run ended before `finish` (call limit, Gemini outage, error). It holds the valid discoveries recorded so far | 1 |

Exit code `2` is bad input or settings. A result has: `outline` (subject, angle, opening section, ordered sections with their purpose, structure, discovery IDs and dependencies, a conclusion with uncertainties, and optional enrichment leads), `discoveries` (with evidence status and the source), `sources`, `unusedDiscoveryIds`, `validationErrors` and `limitations`. Serialized output uses camelCase names; Python and the model's tool inputs use snake_case.

### How evidence is checked

When the model calls `record_discovery`, the application checks the quote at once and replies with the discovery's ID (`D1`, `D2`, ...) and a status the model can act on:

| Status | Meaning |
|---|---|
| verified | The quote was found in a page the agent read |
| excerpt_only | The quote was found only in a short search excerpt. Reading that page upgrades it to verified automatically |
| rejected | Unknown source ID, quote not found, quote under 6 words, or a duplicate. Not recorded. The reply says why, so the model can fix the quote or read the page |

Quotes are matched word for word after ignoring case, spacing, quote and dash styles and markdown symbols; `...` may join parts that appear in order. A paraphrase does not count.

### How the outline is checked

`finish` validates the outline against the stored discoveries: at least 2 supported discoveries; unique section IDs; the opening section exists and comes first and has no dependencies; every section names at least one stored discovery by ID; dependencies point only to earlier sections; the conclusion names uncertainties whenever a used discovery is excerpt-only or has a caveat; enrichment leads refer to real sections (they have no IDs, so no section can depend on one). If the outline is invalid, the errors go back to the model, which may correct it twice. Sections that rest only on search excerpts are noted in the limitations.

Every run, including failed ones, is saved to `runs/<date>_<time>_<query>.json` with the trail, the text each source showed the model, every proposed discovery (accepted with status, rejected with reason) and the result, so runs can be compared and re-checked later. `runs/` is ignored by Git.

## Architecture

```text
your query
   |
__main__.py ---> config.py        checks the model name and API key
   |
   +-----------> trail.py         a new ResearchTrail for this run: the run's application-managed state
   |                 |-- discoveries (discoveries.py)   checked, stored, IDs assigned by the application
   |                 +-- finish_state (finish.py)       validates the outline, builds the result
   |
   +-----------> agent.py         builds the agent with four tools
   |                |
   |                +-- search_web ----> trail --> web_search.py --> Tavily (general web)
   |                |                                           --> Tavily (seed sites only)
   |                |                                           --> Marginalia (small web)
   |                +-- read_page -----> trail --> page_reader.py --> the page itself
   |                +-- record_discovery -> discoveries.py + evidence.py  (quote checked at once)
   |                +-- finish ---------> finish.py + outline.py          (outline validated)
   |
   +-----------> trace.py         runs the agent, prints each step, then the result and the trail
   +-----------> runs.py          saves the run as JSON
```

| File | Responsibility |
|---|---|
| `questbunny_harness/__main__.py` | Command line, exit codes, saving the run |
| `questbunny_harness/config.py` | Loads and checks settings |
| `questbunny_harness/agent.py` | The only file that configures DeepAgents; the loop middleware |
| `questbunny_harness/prompts.py` | The model's instructions |
| `questbunny_harness/schemas.py` | What the model proposes (`Discovery`, `Section`, `Outline`) and what the application builds (`ResearchResult`) |
| `questbunny_harness/trail.py` | Per-run leads, search and read limits, the record of each step, the text each source showed the model, and the four tools |
| `questbunny_harness/discoveries.py` | Stores checked discoveries under application-assigned IDs |
| `questbunny_harness/evidence.py` | Checks one proposed discovery's quote against its source, and finds duplicates |
| `questbunny_harness/outline.py` | Deterministic outline validation |
| `questbunny_harness/finish.py` | The `finish` tool's logic: corrections, degraded and insufficient-evidence results, partial results |
| `questbunny_harness/web_search.py` | Tavily and Marginalia searches, merged and de-duplicated |
| `questbunny_harness/page_reader.py` | Safe page fetching and text extraction |
| `questbunny_harness/trace.py` | Runs the agent and prints the steps and the result |
| `questbunny_harness/runs.py` | Saves each run to `runs/` |
| `questbunny_harness/tools.py`, `data/sources.json` | Milestone 1's curated search, kept for reference but no longer given to the agent |
| `tests/` | Tests, the fake model and the fake research trail |

DeepAgents runs the loop. A small middleware (`ResearchLoopMiddleware` in `agent.py`) forces the model to call a tool on every turn and ends the loop as soon as the application accepts `finish`, so no model call is wasted after the result is final. When the model calls `search_web` or `read_page`, the harness runs it, adds the result to the conversation and calls the model again. Tool arguments that do not fit a tool's schema are returned to the model as an error. Each run stops after 8 model calls. Each call to Gemini has a 120-second timeout and is tried at most twice.

DeepAgents normally adds file tools and a subagent. `agent.py` turns these off, so the model sees only `search_web`, `read_page`, `record_discovery` and `finish`.

### Research limits and safety

- **Per run:** at most 4 searches (each 1 Tavily credit, or 2 with seed sites) and 3 page reads. Failed searches and reads that reached the site count; reads blocked before any request (safety checks, robots.txt) do not.
- **Leads:** only URLs that appeared in search results or as links on a page read in this run can be read.
- **Page safety:** http/https on ports 80 and 443 only, no raw IP addresses, every address must be public, every redirect is checked again (at most 5), robots.txt is respected, downloads stop at 2 MB, HTML and plain text only, text cut at 12,000 characters.
- **Untrusted text:** page and search text is marked as information, never instructions, and the prompt tells the model to ignore instructions inside it.
- **Known limitation:** a site that changes its DNS answer between the address check and the connection (DNS rebinding) could slip past the private-network check.

## Limits

- No seed sites are configured yet, so wide searches use the general web and Marginalia only.
- PDFs and pages that need JavaScript can't be read, and there is no scholarly or archive search yet.
- The evidence check confirms that a quote appears in its source, not that the claim fairly sums it up; that still needs a reader.
- The limits (8 model calls, 4 searches, 3 reads) are small, and nothing is reserved for finishing: a run that reaches the call limit ends with a `partial` result. There is no wall-clock or token limit yet.
- The model decides what to search and why; nothing records a plan or the reason for a search, and near-duplicate queries are not detected yet.
- If the model finishes in the same reply as it records discoveries, the tools run side by side, so `finish` may be checked before a discovery exists.
- There is no memory between runs.
