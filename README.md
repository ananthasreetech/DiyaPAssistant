# Diya Voice Assistant

Diya is a Streamlit voice assistant with isolated UI, core logic, integration
services, and local memory persistence.

## Setup

Use Python 3.13 or newer. Install the project and development tools in an
isolated virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Set `GROQ_API_KEY` and `TAVILY_API_KEY` in a local `.env` file or Streamlit
secrets. Do not commit credentials. Start the app with `streamlit run app.py`;
`run_https.bat` is intended only for local testing.

## Tests and checks

```powershell
pytest
ruff check .
```

## Module layout

- `app.py`: Streamlit page and request lifecycle.
- `ui/`: presentation theme and session-state initialization.
- `core/`: prompt construction and memory domain/persistence logic.
- `services/`: LLM/search, speech recognition, and speech synthesis adapters.
- `tests/`: isolated tests for memory and prompt behavior.
- `config.py`: shared model, search, timeout, and path settings.

## Deployment notes

`diya_memory.json` is a local, single-instance store. For multiple users,
workers, or replicas, replace it with a managed database and isolate memory by
authenticated user. Terminate TLS at a managed reverse proxy and use a secrets
manager in production; the self-signed HTTPS launcher is not a production
deployment configuration.