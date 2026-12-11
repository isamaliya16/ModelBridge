# Multi-LLM Playground

A Streamlit app for exploring, comparing and chatting with models from **OpenAI**, **Google Gemini** and **Groq**
through their official SDKs. Models are discovered live from each provider's API; nothing in the app is mocked.

## Layout

- **Left panel**: choose the tool (Playground, Compare, Conversations, Library, Usage, Diagnostics), then the provider,
  model and generation settings. Provider status and "Reload API keys" are at the bottom.
- **Main area**: only the request and response (prompt box, streamed answer, results).

## Quick start

Requires Python 3.11+.

```bash
cd multi_llm_playground
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Set your API keys (in code, not in the app)

There is no key form in the app. Use **one** of these (details are also written at the top of `config/api_keys.py`):

**A) `.env` file (recommended).** Copy `.env.example` to `.env` next to `app.py` and fill in what you have:

```
OPENAI_API_KEY=your-openai-key
GEMINI_API_KEY=your-gemini-key
GROQ_API_KEY=your-groq-key
```

**B) Paste into `config/api_keys.py`:**

```python
MANUAL_KEYS = {
    "openai": "your-openai-key",
    "gemini": "your-gemini-key",
    "groq":   "your-groq-key",
}
```

Leave a provider empty to skip it. Priority: `MANUAL_KEYS` > `.env`/environment > `.streamlit/secrets.toml`.
If you edit keys while the app is running, click **Reload API keys** (left panel, or the Diagnostics page).
Do not commit `.env`, or `api_keys.py` after pasting real keys.

### 2. Run

```bash
python run.py
```

`run.py` works from any folder and always loads this project's light theme. `streamlit run app.py` also works **if you run it
from inside the project folder**. From another folder Streamlit cannot find `.streamlit/config.toml`, so it falls back to your
OS theme (the app stays readable in dark mode and tells you how to switch back to light).

## Where to change things (no hard-coded lists)

| I want to... | Edit |
|---|---|
| Add or change a provider's key variable / fallback models | `config/provider_config.py` |
| Add a page or tool in the left menu | one line in `components/pages.py` plus a `render(sel)` function |
| Change default sliders / prompt templates | `DEFAULT_PARAMS`, `PROMPT_TEMPLATES` in `config/provider_config.py` |
| Change timeouts, retries, cache time | environment variables below |
| Change colours | `.streamlit/config.toml` (theme) and `assets/styles.css` |

| Variable | Default | Purpose |
|---|---|---|
| `PLAYGROUND_DB_PATH` | `data/playground.db` | SQLite file |
| `REQUEST_TIMEOUT` | `60` | Seconds per provider request |
| `MAX_RETRIES` | `3` | Total attempts for retryable failures |
| `MODEL_CACHE_TTL` | `600` | Seconds before the model list is re-fetched |
| `COMPARE_WORKERS` | `6` | Concurrent requests in Compare |
| `FALLBACK_MODELS_OPENAI/GEMINI/GROQ` | short built-in lists | Used **only** if live model discovery fails |

## Features

- Live model discovery, refresh, new/removed notice, deprecated flag, favorites, recents
- Streaming chat: Markdown, code highlighting, tables, LaTeX; copy, download (.md/.txt/code), regenerate, clear, export
- Settings shown only if the model supports them; unsupported parameters are never sent
- Multi-model comparison run concurrently, failures isolated per model
- SQLite conversation history (open, rename, delete, export), prompt library, usage dashboard that keeps
  **provider-reported** and **estimated** tokens separate (no costs are invented)
- Retry with exponential backoff for rate limits, network errors, timeouts and 5xx; never for auth, quota, bad-request
  or model-not-found; streams are only retried before the first token

## Security

Keys are read from your code/environment into server memory only. They are never shown in the UI, written to the database
or files, logged (a hook redacts key-shaped text), or placed in `st.cache_*`. Each key goes only to its own provider's SDK.
If you deploy this for several people, put it behind HTTPS and authentication: everyone who can reach the app can use your keys.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Offline tests cover the real provider SDKs against simulated HTTP (listing, payloads, streaming, error mapping), retry rules,
chat/compare orchestration, the database, and the whole UI driven headlessly. They do **not** replace a check with your own keys.

## Notes and limitations

- OpenAI's list API does not report capabilities or context sizes, so parameter support is inferred from the model ID and
  shown as "not reported" where unknown. If a model rejects a setting you get a clear message, not a traceback.
- Gemini and Groq penalty parameters are not exposed (support varies by model).
- Reasoning models count hidden thinking tokens against *Max output tokens*; an empty reply at the limit is reported with that hint.
- No theme switcher; the design is a fixed light theme.
