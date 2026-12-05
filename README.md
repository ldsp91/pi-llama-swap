# pi-llama-swap

A [Pi](https://github.com/earendil-works/pi) coding-agent extension that registers a **`llamaswap`** model provider for a [llama-swap](https://github.com/mostlygeek/llama-swap) server. Models are discovered **live** from the server's OpenAI-compatible `/v1/models` endpoint — nothing has to be hardcoded in `~/.pi/agent/models.json`.

Beyond plain registration, the extension:

- Adds a **`/login llamaswap`** flow (URL + optional API key, validated on save).
- Discovers each model's **reasoning capability** from llama-swap metadata and, for loaded models, from the live `/props` chat template.
- Detects **context window** (`/props n_ctx` or fields llama-swap reports) and **vision** modality.
- Maps everything into Pi's native `reasoning` / `thinkingLevelMap` metadata and OpenAI-completions `chat-template` thinking format.
- Never triggers a model load: read-only passthroughs (`/props`) are only queried for models `/running` already reports as ready.

## Install

```bash
# from git
pi install git:github.com/ldsp91/pi-llama-swap

# or from npm (when published)
pi install npm:pi-llama-swap

# or clone into your extensions directory
git clone https://github.com/ldsp91/pi-llama-swap.git ~/.pi/agent/extensions/pi-llama-swap
```

Try it once without installing:

```bash
pi -e /path/to/pi-llama-swap
```

## Configuration

Pick any one, in this priority order:

1. **`/login llamaswap`** — interactive: asks for the server URL and an optional API key (llama-swap `apiKeys` / `LLAMASWAP_API_KEYS`), validates the connection, and stores the credential (URL + key) in `~/.pi/agent/auth.json`. Remove with `/logout llamaswap`.
2. **Environment variables** — `LLAMASWAP_BASE_URL` (+ optional `LLAMASWAP_API_KEY`).
3. **Hardcoded default** — edit `DEFAULT_BASE_URL` in `index.ts`.

## Commands

| Command | Description |
|---|---|
| `/llamaswap` | Check the connection, re-fetch the catalog, and print each model's load state plus how its reasoning capability was determined. |
| `/llamaswap --probe` | Additionally probe models with unknown reasoning capability — **one minimal request each; this loads/evicts models via llama-swap's swap logic.** |

Then select models with `/model` — the `llamaswap/*` catalog refreshes whenever you open it.

## How capability discovery works

Per model, highest priority first:

1. **Manual overrides** — `MODEL_OVERRIDES` at the top of `index.ts` (always wins).
2. **Live `/props`** — for *loaded* models only; the chat template is the truth and can override config metadata.
3. **llama-swap metadata** — declare reasoning support in the llama-swap config (`metadata:` block under `meta.llamaswap`, or `reasoning`, `supported_reasoning_efforts`, `supported_parameters`, `enable_thinking`, ...). Missing metadata means *unknown* — never assumed supported.
4. **Active probing** — optional, off by default (`PROBE_ON_REFRESH`); use `/llamaswap --probe` to run it on demand.

Context window priority: manual override > live `/props n_ctx` > fields llama-swap reports on `/v1/models` (`capabilities.context`, `context_window`, `context_length`, `meta.n_ctx`) > fallback. Note that llama-swap only fills those `/v1/models` fields after a model has been loaded once, or when you set `capabilities: context: N` in its config.

Non-chat entries (stable-diffusion, audio, whisper, ...) are filtered out automatically. The last successful catalog is persisted by Pi, so `pi --list-models` and offline startup still show the last known models.

## Testing

```bash
node index.test.cjs
```

The suite spins up mock llama-swap HTTP servers and covers catalog handling, load-state logic, props enrichment (and the guarantee that unloaded models are never loaded), reasoning metadata conventions, probing, override precedence, capability caching, and the `/login llamaswap` auth interface.

## License

MIT