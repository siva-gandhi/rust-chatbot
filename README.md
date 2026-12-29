# rust-chatbot

A Rust CLI chatbot that streams replies token-by-token from OpenAI, Google Gemini, or any OpenAI-compatible endpoint (including local open-source models via Ollama, LM Studio, vLLM, etc.).

## Setup

```sh
cp .env.example .env
# edit .env: set PROVIDER and the matching API key (see .env.example)
cargo run
```

Examples:

```sh
# OpenAI (default)
OPENAI_API_KEY=... cargo run

# Gemini — key from Google AI Studio
PROVIDER=gemini GEMINI_API_KEY=... MODEL=gemini-2.0-flash cargo run

# Ollama — local open-source models, no key needed
ollama pull llama3.2
PROVIDER=ollama MODEL=llama3.2 cargo run

# Any other OpenAI-compatible server (LM Studio, vLLM, llama.cpp, ...)
PROVIDER=openai-compatible API_URL=http://localhost:1234/v1/chat/completions \
  OPENAI_API_KEY=dummy MODEL=your-model cargo run
```

`.env` is gitignored; never commit API keys. On a TTY you get line editing and in-memory command history; when stdin is piped, prompts and labels are suppressed so output can be used in scripts.

## Docker Deployment

You can build and run the chatbot inside a Docker container:

```sh
# Build the Docker image
docker build -t rust-chatbot .

# Run interactively with environment variables or an .env file
docker run -it --rm --env-file .env rust-chatbot
```

For specific providers:
```sh
docker run -it --rm -e OPENAI_API_KEY=your_key rust-chatbot
```


## Commands

| Command | Description |
| --- | --- |
| `/help` | Show commands |
| `/clear` | Clear conversation history (keeps the system prompt) |
| `/history` | Show message count and byte size |
| `/exit`, `exit`, `quit`, Ctrl-D | Quit |

Only single-token `/word` lines are treated as commands (unknown ones get "Unknown command"); anything else starting with `/` — e.g. a Unix path — is sent to the model. Ctrl-C while waiting for or streaming a reply interrupts that turn.

## Configuration (`.env` or environment)

| Variable | Default | Description |
| --- | --- | --- |
| `PROVIDER` | `openai` | `openai`, `openai-compatible`, `ollama`, or `gemini` |
| `OPENAI_API_KEY` (or `API_KEY`) | required for OpenAI-compatible | Bearer token; optional/dummy for local servers like Ollama |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | required for Gemini | Sent as the `x-goog-api-key` header (no OpenAI-key fallback) |
| `API_URL` | depends on provider (see below) | OpenAI-compatible: full chat completions URL. Gemini: API base URL (`.../v1beta`). Must not embed credentials; cleartext `http://` to a non-local host warns at startup |
| `MODEL` | depends on provider (see below) | Model name |
| `SYSTEM_PROMPT` | `You are a helpful, concise assistant.` | Initial system message; must fit within `MAX_HISTORY_BYTES` |
| `MAX_HISTORY` | `20` | Soft maximum messages kept, including the system prompt. The latest exchange is always kept, so values below 3 behave as 3 |
| `MAX_HISTORY_BYTES` | `131072` | Soft maximum history size, in approximate serialized-JSON bytes (excluding the request wrapper), subject to the same latest-exchange guarantee |
| `MAX_INPUT_BYTES` | `32768` (max 1048576) | Maximum bytes per input line; streamed replies are also capped here (with a warning) |
| `CONNECT_TIMEOUT_SECS` | `10` | TCP connect timeout |
| `STREAM_TIMEOUT_SECS` | `300` | Total per-request timeout, including streaming; must be ≥ the connect timeout |
| `MAX_RETRIES` | `2` (max 10) | Retries for connect/timeout transport errors, HTTP 429, and 5xx. A `Retry-After` over 120s fails immediately instead of being waited out |

Provider defaults when `API_URL`/`MODEL` are unset: 

OpenAI-compatible → `https://api.openai.com/v1/chat/completions` + `gpt-4o-mini`;

Gemini → `https://generativelanguage.googleapis.com/v1beta` + `gemini-2.0-flash`; 

Ollama → `http://localhost:11434/v1/chat/completions` + `llama3.2`.

## Design notes

- `src/config.rs` loads and validates configuration at startup (fails fast with a clear message instead of panicking): `.env` is read into a map (real environment wins, no process-env mutation), values are trimmed, numeric settings are range-checked, and `API_URL` must be a credential-free http(s) URL. The API key and any URL query are redacted from `Debug` output.
- `src/history.rs` trims old complete user/assistant pairs, preserving the system prompt and message pairing, against an approximate serialized-JSON byte budget (overhead and escaping counted); oversized user and assistant messages are truncated at a UTF-8 boundary. The latest exchange is never trimmed away.
- `src/sse.rs` incrementally parses Server-Sent Events, handling `\n`/`\r\n`, `data:` with or without a space, comments, UTF-8 split across chunks, unterminated final lines, and a 1 MiB per-line limit (checked for complete and incomplete lines) with linear-time rescanning across chunks.
- `src/api.rs` dispatches on `ProviderKind`: OpenAI-compatible chat completions (OpenAI, Ollama, LM Studio, ...) and Gemini (`:streamGenerateContent?alt=sse`, with system/assistant→`model` role translation and `candidates[].content.parts[].text` extraction) share the retry-with-backoff sender and SSE streaming reader. Adding a provider means a request builder + a chunk extractor. Details: redirects are not followed, `Accept: text/event-stream` is sent, only transient transport errors (connect/timeout/body) and 429/5xx are retried, `Retry-After` (delta-seconds or a validated HTTP-date) is honoured up to 120 s, error bodies are capped at 4 KiB and stripped of control characters, stream-level `error`/`refusal`/`content_filter` and Gemini finish reasons (`SAFETY`, `MAX_TOKENS`, …) surface as warnings, and accumulated replies are capped at `MAX_INPUT_BYTES` while streaming. Warned/truncated replies are stored with a `[truncated]` marker.
- `src/ui.rs` handles interactive/piped input (byte-capped in both modes) and buffered, error-safe stdout writes (labels/banner only when stdout is a terminal too). Ctrl-C during a piped read, retry backoff, or streaming interrupts the turn.

## Development

```sh
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

CI (`.github/workflows/rust.yml`) runs the same three checks. Minimum supported Rust is 1.87.
