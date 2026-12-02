# 🎵 Multi-Agent Support Crew

A customer-support assistant for an online music store, built from **three cooperating AI agents**:
a **supervisor** that reads each question and routes it to a **Music agent** (catalog: artists, albums, songs, genres)
or an **Invoice agent** (the customer's own purchases), after first **verifying who the customer is**.

It runs **for free** on Groq's free tier, with Gemini as an automatic backup, and comes with a chat app and
**45 automated tests** that run on every push.

> **Based on** [langchain-ai/langgraph-101](https://github.com/langchain-ai/langgraph-101) (MIT License).
> I took its music-store multi-agent demo, audited the code, fixed the bugs and gaps I found, and added tests, CI,
> resilience and a chat app. Everything I changed is listed below.

![Tests](https://github.com/Jagadeesh0114/multi-agent-support-crew/actions/workflows/tests.yml/badge.svg)

---

## Demo

| Music question → Music agent | Invoice question → Invoice agent |
|---|---|
| ![Music agent answering](docs/screenshots/chat-music.png) | ![Invoice agent answering](docs/screenshots/chat-invoice.png) |

---

## How it works

```mermaid
flowchart LR
    C([Customer]) --> V[Verify identity<br/>ID, email or phone]
    V -- not found --> A[Ask again] --> V
    V -- verified --> M[Load memory<br/>saved music taste]
    M --> S{{Supervisor}}
    S --> MA[Music agent<br/>4 SQL tools]
    S --> IA[Invoice agent<br/>3 SQL tools]
    MA --> S
    IA --> S
    S --> W[Save memory] --> R([Reply])
    DB[(Chinook music-store<br/>SQLite database)] -.-> MA
    DB -.-> IA
```

- **Verify identity**: the customer gives an ID, email or phone number, which is checked against the database.
- **Supervisor**: an agent whose "tools" are the two sub-agents; it decides who should answer.
- **Music / Invoice agents**: each has its own SQL tools over the Chinook sample database.
- **Memory**: remembers each customer's music taste across conversations.

---

## What I improved

### Bugs found and fixed

| # | Problem in the original | Fix | Proven by |
|---|---|---|---|
| 1 | The "invoices by unit price" tool **crashed every time**: it used `customer_id` before defining it | Define it before the query | `test_invoice_tools.py` |
| 2 | **Anyone could read anyone's invoices**: any number was accepted as a customer ID, and a failed email lookup was reported as *"verified… customer id None"* | Only accept customers that really exist; never report a failed lookup as verified | `test_verification.py` |
| 3 | **SQL injection**: text from the AI was pasted straight into SQL (an artist like *Guns N' Roses* broke the query) | Parameterized SQL in all 7 tools and in the identity lookup | `test_music_tools.py`, `test_invoice_tools.py` |
| 4 | The database was **downloaded from the internet on every import**, a separate copy per agent (startup failed when the connection dropped) | Load once from a local file, shared by all agents | `test_database.py` |
| 5 | A **paid model was hard-coded** | Model chosen in `.env`; runs on free Groq | — |
| 6 | **One imperfect AI response crashed the whole conversation** (the identity and memory steps required a perfectly filled form) | Sensible defaults, a pattern-match backup for IDs/emails/phones, and the memory step can never crash a reply | `test_verification.py`, `test_memory.py` |

### Added

| | What | Where |
|---|---|---|
| A | **45 tests** that need **no API key** (fake models stand in for the AI, including models that fail on purpose) | `tests/` |
| B | **GitHub Actions CI**: every push runs the tests | `.github/workflows/tests.yml` |
| C | **Streamlit chat app** showing which agent handled each answer, verification status and remembered taste | `app/` |
| D | **Retry + backup model**: a failed model call is retried, then sent to Gemini | `utils/models.py` |
| E | Supervisor rules: identity can't be switched mid-conversation; always call a sub-agent instead of stalling | `music_store_supervisor.py` |

### Things the tests caught along the way
- A fix that had been applied to only **one of the two** verification graphs.
- Free models occasionally return malformed tool calls; that is why the retry + backup layer exists.

---

## Run it yourself (free)

**Needs:** [uv](https://docs.astral.sh/uv/), a free [Groq API key](https://console.groq.com), and optionally a free [Gemini API key](https://aistudio.google.com) for the backup model.

```bash
git clone https://github.com/Jagadeesh0114/multi-agent-support-crew.git
cd multi-agent-support-crew
uv sync
cp .env.example .env      # Windows: copy .env.example .env
```

Put this in `.env`:

```
GROQ_API_KEY="your-groq-key"
GOOGLE_API_KEY="your-gemini-key"
MODEL="groq:qwen/qwen3.8-27b"
FALLBACK_MODEL="google_genai:gemini-2.5-flash"
```

**Chat app**
```bash
uv run streamlit run app/streamlit_app.py
```
Try: `My customer ID is 5` → `What albums do you have by AC/DC?` → `Which of my invoices had the highest unit price?`
(Customer IDs 1–59 exist; try `999` to see verification refuse it.)

**LangGraph Studio** (see each step of the graph)
```bash
uv run langgraph dev
```

**Tests**
```bash
uv run pytest -q
```

---

## Project structure

```
agents/music_store/
  music_agent.py                     Music sub-agent + 4 SQL tools
  invoice_agent.py                   Invoice sub-agent + 3 SQL tools
  music_store_supervisor.py          Supervisor that routes to the sub-agents
  music_store_supervisor_with_interrupt.py               + identity check
  memory_enabled_music_store_supervisor_with_interrupt.py + identity check + memory (main graph)
app/
  streamlit_app.py                   Chat page
  chat_logic.py                      Glue between the page and the agents (tested)
utils/
  models.py                          Model, backup model, retry logic
  utils.py                           Loads the database once
data/Chinook_Sqlite.sql              Music-store sample database
tests/                               45 tests, no API keys needed
```

The other example agents from the original repo (weather, email, research, deep agent) are still in `agents/`
but are not registered in `langgraph.json`, so they don't need extra API keys.

---

## Known limitations

- **Identity is knowledge-based**: knowing a real customer ID is enough to be verified. A real system would add a second factor (for example, email + phone, or a one-time code).
- **Free-tier limits**: Groq's free plan caps requests per minute; very fast back-to-back questions may hit it (the backup model helps).
- **Demo data**: Chinook is a fictional store; memory is held in RAM and resets when the app restarts.

## Next steps

- A **Refund agent** that drafts a refund and waits for human approval before "executing" it
- **Langfuse tracing** to see every step and its cost
- An **evaluation set** of ~20 questions to compare Groq vs Gemini on accuracy and routing

---

**Author:** Sudharshana Suryanarayanan · Built on LangChain, LangGraph and Streamlit
