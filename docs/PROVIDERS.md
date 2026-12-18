# Providers

`dtk providers` lists what is registered. Each config section picks one with `provider`
and passes the rest of the section to it.

## Models: `[llm]`

| Provider | Settings | Notes |
|---|---|---|
| `openai_compat` | `base_url`, `model`, `api_key_env`, `json_mode`, `temperature`, `max_tokens`, `timeout` | Any OpenAI-style `/chat/completions` server. `json_mode`: `object` (default), `schema` (sends the doc type's schema as a constrained-output request), `none`. |
| `bedrock` | `model`, `region`, `temperature`, `max_tokens` | Converse API. Credentials from the boto3 chain. |
| `vertex` | `model`, `project`, `location`, `temperature`, `max_tokens` | `google-genai` SDK in Vertex mode. Application Default Credentials. |
| `huggingface` | `model`, `device_map`, `max_tokens` | Loads a chat model with `transformers` in this process. |
| `scripted` | `responses` | Returns canned answers in order. For tests. |

Set `temperature = false` to leave the parameter out for models that reject it.

Local servers:

```toml
[llm]
provider = "openai_compat"
base_url = "http://localhost:11434/v1"    # Ollama
# base_url = "http://localhost:8000/v1"   # vLLM
# base_url = "http://localhost:1234/v1"   # LM Studio
model = "<model name as the server knows it>"
```

## Text extraction: `[parser]`

Chosen by file suffix. `text`, `html`, `docx` and `pdf` are automatic; `pdf` needs the
`.[pdf]` extra. Images go to the provider named in `ocr`. A PDF with no text layer also
goes to `ocr` when that provider reads PDFs.

| Provider | Reads | Settings |
|---|---|---|
| `tesseract` | images | `lang`. Needs the Tesseract binary and `.[ocr]`. |
| `textract` | images, single-page PDFs | `region` |
| `documentai` | images, PDFs | `project`, `location`, `processor_id` |

Force a parser for a suffix:

```toml
[parser.by_suffix]
".pdf" = "documentai"
```

## Embeddings: `[embedder]`

| Provider | Settings |
|---|---|
| `hash` | `dimensions`. Offline, lexical only. |
| `openai_compat` | `base_url`, `model`, `api_key_env` |
| `bedrock` | `model`, `region`. Titan request shape. |
| `vertex` | `model`, `project`, `location` |
| `huggingface` | `model` (sentence-transformers) |

Changing the embedder changes the vector size. Start a new store when you switch.

## Vector storage: `[store]`

| Provider | Settings |
|---|---|
| `jsonl` | `path` |
| `pgvector` | `table`, `dsn_env`. Uses the standard `PG*` variables when `dsn_env` is unset. Creates the table on first write. |
| `none` | Discards chunks. Or set `pipeline.embed = false`. |

## Results: `[sink]`

| Provider | Settings |
|---|---|
| `stdout` | |
| `file` | `path` (JSON lines) |
| `webhook` | `url`, `secret_env`, `timeout`. Signs the body: `X-DTK-Signature: sha256=<HMAC-SHA256 hex>`. |

A webhook that answers with an error fails the run. In the worker that leaves the
document in the queue to be retried.

## Input: fetchers and `[queue]`

Fetchers are chosen by URI scheme: a plain path, `s3://bucket/key`, `gs://bucket/key`.
Anything larger than `pipeline.max_bytes` is refused.

| Queue | Settings | Behaviour |
|---|---|---|
| `dir` | `path`, `idle_seconds` | Files move to `done/` or `failed/` inside the folder. |
| `sqs` | `url`, `region`, `batch`, `wait_seconds` | Accepts S3 event notifications, `{"uri": "..."}`, or a bare URI. A failed message is left for the visibility timeout and the queue's dead-letter policy. |

## Writing your own

Subclass the contract in [doctypekit/base.py](../doctypekit/base.py), decorate it with
`@register(kind, name)`, and list its module under `plugins`. Keep the constructor free of
network calls so `dtk doctor` stays offline.
