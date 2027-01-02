# QuestBunny Research Harness

A small, local AI research agent for learning how agents work and trying out the research workflow intended for QuestBunny. It is an experiment, separate from the QuestBunny app.

**Current stage (research engine):** one agent with six tools. You give it a query; the model searches the web, reads the most promising pages, may follow links to deeper sources, **records discoveries** (each checked against the source text at once), **compares its claims with their sources** and **finishes with a narrative outline** that arranges those discoveries into a path for a reader. The application, not the model, owns the discoveries, the evidence checks, the outline validation and the final result. The terminal shows each step, and each run is saved as JSON.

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
| `OPENALEX_API_KEY` | No | Scholarly search. Works without a key on a small free daily budget (about 100 searches) shared by your network; a [free key](https://openalex.org/settings/api) raises it |
| `QUESTBUNNY_MODEL` | No | Defaults to `google_genai:gemini-3.6-flash`. Must start with `google_genai:` |

`.env` is ignored by Git. Never put a real key in `.env.example`. On Gemini's free tier, Google may use your content to improve its products, and search queries are sent to Tavily and Marginalia, so do not send private information.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The tests use a scripted fake model, fake search results and a fake web. They need no API key, make no API calls and block any real network or DNS access.

## Run the harness

This calls Gemini, Tavily, Marginalia and OpenAlex and reads real web pages, so it needs keys and uses your quota:

```powershell
.\.venv\Scripts\python.exe -m questbunny_harness "Find something surprising about octopuses"
```

The output shows the task, each tool request with its arguments, each tool result, and at the end the **result**, the research trail and a summary of times and retries. Each step shows how long it took, and Gemini retries are shown as `RETRY` steps. The model's private reasoning is not shown.

### Resuming a run that stopped

If a run stops early (Gemini is busy, the quota is used up), continue it instead of starting again:

```powershell
.venv\Scripts\python.exe -m questbunny_harness --resume
```

This picks the newest unfinished run; to choose one, give its file: `--resume runs\<file>.json`. The plan, sources and discoveries are kept (each discovery's evidence is checked again), and searches and page reads already used still count. Model calls and time start fresh. It works on a different model or day, and the result is saved as a new file.

### The result

The result is built by the application from its own state, never copied from the model's reply. It has a `status`:

| Status | Meaning | Exit code |
|---|---|---|
| `complete` | The model finished with an outline that passed validation | 0 |
| `degraded` | The outline still failed validation after 2 corrections. It is returned as submitted, with `validationErrors`, nothing dropped | 1 |
| `insufficient_evidence` | The model said so, or fewer than 2 supported discoveries remained | 1 |
| `partial` | The run ended before `finish` (call limit, Gemini outage, error). It holds the valid discoveries recorded so far, and the outline if the run stopped during the claim check | 1 |

Exit code `2` is bad input or settings. A result has: `plan` (understanding, tags, search intent, angles, kinds of discovery sought, source types), `outline` (subject, angle, opening section, ordered sections with their purpose, structure, discovery IDs and dependencies, a conclusion with uncertainties, and optional enrichment leads), `directions` (where to go next), `discoveries` (with evidence status, claim check and the source), `sources`, `unusedDiscoveryIds`, `validationErrors` and `limitations`. Serialized output uses camelCase names; Python and the model's tool inputs use snake_case.

### How research is planned

Before anything else the model calls `record_plan`: what the curiosity is really about, tags, search intent, up to 4 angles, the kinds of discovery to look for and where good material is likely to be. Until a plan is recorded, `search_web` and `read_page` are refused without being counted. The model may revise the plan twice; the latest version is kept. The application checks the plan's shape, not whether the research followed it.

### How evidence is checked

When the model calls `record_discovery`, the application checks the quote at once and replies with the discovery's ID (`D1`, `D2`, ...) and a status the model can act on:

| Status | Meaning |
|---|---|
| verified | The quote was found in a page the agent read |
| abstract_only | The quote was found in a paper's abstract. It is what the study reports; the paper itself was not read |
| excerpt_only | The quote was found only in a short search excerpt. Reading that page upgrades it to verified automatically |
| rejected | Unknown source ID, quote not found, quote under 6 words, or a duplicate. Not recorded. The reply says why, so the model can fix the quote or read the page |

Quotes are matched word for word after ignoring case, spacing, quote and dash styles and markdown symbols; `...` may join parts that appear in order. A paraphrase does not count.

### How claims are checked

A real quote can still carry an exaggerated claim. So the application answers the first valid outline with `check_claims`: every headline, claim and "why interesting" next to about 500 characters of source text on each side of its quote. The model calls `finish` again with a verdict on each, and corrected wording where it went too far. This normally costs one extra model call. Each discovery in the result says how that went (`claimCheck`):

| Value | Meaning |
|---|---|
| kept | The model compared it with the source and left it as it was |
| corrected | The model reworded it. The run file keeps the first wording under `original` |
| flagged | The model named a problem but did not fix it; it is listed in the limitations |
| unchecked | It was not compared (the model skipped it, or no call was left); listed in the limitations |

Only the wording can change, never the quote or the source. In each discovery, `evidenceQuote` is the source's own words, `claim` is the model's summary of them, and `whyInteresting` is its interpretation.

### Where to go next

With its outline the model proposes 2 to 4 `directions`, usually 3: the ways a reader could continue, which QuestBunny calls Burrow Bubbles. Each has a `destination`, a `connection` (why it follows), the discovery it grows from, and optionally a short `actionCue` and a page the run found as a starting point (`leadUrl`). The application gives them IDs (`B1`, `B2`, ...).

Checked: the number of directions, that the discovery exists, that the page was really seen in this run, that no label is vague ("Learn more") or repeats the subject, and that no two have nearly the same label. Problems go back to the model like outline errors and share its two corrections. Not checked: whether a direction is surprising, or whether two differently worded ones lead to the same place. Directions are suggestions. They have not been researched and are never evidence. Choosing one to start the next Dig is not built yet.

### How the outline is checked

`finish` validates the outline against the stored discoveries: at least 2 supported discoveries; unique section IDs; the opening section exists and comes first and has no dependencies; every section names at least one stored discovery by ID; dependencies point only to earlier sections; the conclusion names uncertainties whenever a used discovery is abstract-only, excerpt-only or has a caveat; enrichment leads refer to real sections (they have no IDs, so no section can depend on one). If the outline is invalid, the errors go back to the model, which may correct it twice. Sections that rest only on abstracts or search excerpts are noted in the limitations.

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
   +-----------> agent.py         builds the agent with six tools
   |                |
   |                +-- record_plan ---> trail                           (required before research)
   |                +-- search_web ----> trail --> web_search.py --> Tavily (general web)
   |                |                                           --> Tavily (seed sites only)
   |                |                                           --> Marginalia (small web)
   |                +-- search_scholarly -> trail --> scholarly_search.py --> OpenAlex (paper abstracts)
   |                +-- read_page -----> trail --> page_reader.py --> the page itself
   |                +-- record_discovery -> discoveries.py + evidence.py  (quote checked at once)
   |                +-- finish ---------> finish.py + outline.py + claims.py  (outline and directions validated, claims compared)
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
| `questbunny_harness/schemas.py` | What the model proposes (`Plan`, `Discovery`, `Section`, `Outline`) and what the application builds (`ResearchResult`) |
| `questbunny_harness/trail.py` | Per-run leads, search and read limits, the record of each step, the text each source showed the model, and the four tools |
| `questbunny_harness/discoveries.py` | Stores checked discoveries under application-assigned IDs |
| `questbunny_harness/evidence.py` | Checks one proposed discovery's quote against its source, and finds duplicates |
| `questbunny_harness/claims.py` | The claim check: shows the model each claim beside its source text, and reports what was not checked |
| `questbunny_harness/directions.py` | Checks the suggested ways to continue and gives them IDs |
| `questbunny_harness/outline.py` | Deterministic outline validation |
| `questbunny_harness/finish.py` | The `finish` tool's logic: corrections, degraded and insufficient-evidence results, partial results |
| `questbunny_harness/web_search.py` | Tavily and Marginalia searches, merged and de-duplicated |
| `questbunny_harness/scholarly_search.py` | OpenAlex search: papers with their abstracts and citations |
| `questbunny_harness/page_reader.py` | Safe page fetching and text extraction |
| `questbunny_harness/trace.py` | Runs the agent and prints the steps and the result |
| `questbunny_harness/resume.py` | Continues a saved run that stopped before it finished |
| `questbunny_harness/runs.py` | Saves each run to `runs/` |
| `questbunny_harness/tools.py`, `data/sources.json` | Milestone 1's curated search, kept for reference but no longer given to the agent |
| `tests/` | Tests, the fake model and the fake research trail |

DeepAgents runs the loop. A small middleware (`ResearchLoopMiddleware` in `agent.py`) forces the model to call a tool on every turn and ends the loop as soon as the application accepts `finish`, so no model call is wasted after the result is final. When the model calls `search_web` or `read_page`, the harness runs it, adds the result to the conversation and calls the model again. Tool arguments that do not fit a tool's schema are returned to the model as an error. Each run is bounded by a budget (below). Each call to Gemini has a 120-second timeout and is tried at most twice. The exception is a 503 (Gemini is overloaded): the harness then waits 10, 20 and 40 seconds between up to 4 attempts. A per-minute rate limit (429) is waited out for as long as Gemini asks, up to 3 times per call; a used-up daily quota ends the run at once. If a timeout comes when there is too little time for the usual second attempt, it is retried once with the time that remains. The harness does not start a retry that cannot fit in the run's time limit, and it shortens a retry's timeout to the time left.

DeepAgents normally adds file tools and a subagent. `agent.py` turns these off, so the model sees only `record_plan`, `search_web`, `search_scholarly`, `read_page`, `record_discovery` and `finish`.

### Research limits and safety

- **Per run (defaults, all configurable):** 8 searches, web and scholarly together (each web search costs 1 Tavily credit, or 2 with seed sites), 6 page reads, 20 model calls, 10 minutes, 60 distinct sources, and optionally a token limit. Set `QUESTBUNNY_MAX_SEARCHES`, `_MAX_READS`, `_MAX_MODEL_CALLS`, `_MAX_SECONDS`, `_MAX_SOURCES` or `_MAX_TOKENS` in `.env` (see `.env.example`); bad values stop the run with an explanation. Failed searches and reads that reached the site count; reads blocked before any request (safety checks, robots.txt) do not.
- **Reserved finishing:** the last 4 model calls (one `finish`, the claim check and two corrections) and the last 120 seconds are kept for finishing. When either is reached, or 80% of a token limit, the model gets a BUDGET NOTICE and is offered only `record_discovery` and `finish`. A run past its time or token limit stops, and the best valid partial result is still saved. `budget.py` holds the limits and counters.
- **Wasted searches:** a search whose words nearly match an earlier query (same site) is refused without being counted. Every search and read can carry a short `reason`, and the trail marks query terms (names, years) that no earlier result showed, so a query built on the model's own guess is visible.
- **Leads:** only URLs that appeared in search results or as links on a page read in this run can be read.
- **Page safety:** http/https on ports 80 and 443 only, no raw IP addresses, every address must be public, every redirect is checked again (at most 5), robots.txt is respected, downloads stop at 2 MB, HTML and plain text only, text cut at 12,000 characters.
- **Untrusted text:** page and search text is marked as information, never instructions, and the prompt tells the model to ignore instructions inside it.
- **Known limitation:** a site that changes its DNS answer between the address check and the connection (DNS rebinding) could slip past the private-network check.

## Limits

- No seed sites are configured yet, so wide searches use the general web and Marginalia only.
- PDFs and pages that need JavaScript can't be read, scholarly search covers abstracts only, and there is no archive search yet.
- The evidence check confirms that a quote appears in its source. The claim check makes exaggeration less likely, but the model is judging its own wording, and it is shown only the text near the quote, so a reader should still check claims before publishing. The claim check has not been run against live Gemini yet.
- Token limits only work if Gemini reports usage. A `finish` in the same reply as `record_discovery` is dropped and must be sent again, which costs a model call.
- The model decides what to search and why. Its plan, reasons and unseen terms are recorded for you to read, but nothing checks that the research followed the plan. A plan may name archives, but there is no dedicated archive search.
- There is no memory between runs.
