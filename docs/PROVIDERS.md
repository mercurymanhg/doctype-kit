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
Texts are sent `batch` at a time (default 64).

## Vector storage: `[store]`

| Provider | Settings |
|---|---|
| `jsonl` | `path`. The file is created readable by its owner only. |
| `pgvector` | `table`, `dsn_env`. Uses the standard `PG*` variables when `dsn_env` is unset. Creates the table on first write; have an admin run `CREATE EXTENSION vector` once so the application role does not need that right. |
| `none` | Discards chunks. Or set `pipeline.embed = false`. |

## Results: `[sink]`

| Provider | Settings |
|---|---|
| `stdout` | |
| `file` | `path` (JSON lines) |
| `webhook` | `url`, `secret_env`, `timeout` |

With `secret_env` set, each request carries `X-DTK-Timestamp` (Unix seconds) and
`X-DTK-Signature: sha256=<hex>`, the HMAC-SHA256 of `<timestamp>.<raw body>` under the
secret. The receiver should recompute it and reject old timestamps. If the variable is
named but empty, nothing is sent and the run fails. Use an `https://` URL.

A webhook that answers with an error fails the run, and the worker hands the document
back to its queue: SQS redelivers it, the `dir` queue moves it to `failed/`.

## Input: fetchers and `[queue]`

Fetchers are chosen by URI scheme: a plain path, `s3://bucket/key`, `gs://bucket/key`.
Anything larger than `pipeline.max_bytes` is refused.

| Queue | Settings | Behaviour |
|---|---|---|
| `dir` | `path`, `idle_seconds` | Files move to `done/` or `failed/` inside the folder. Move a file back to retry it. Symlinks are ignored. |
| `sqs` | `url`, `region`, `batch` (default 1), `wait_seconds`, `allowed_schemes` (default `["s3"]`), `buckets` | Accepts S3 event notifications (direct or through SNS), `{"uri": "..."}`, or a bare URI. A message is deleted only when every document in it succeeded; otherwise it returns after the visibility timeout and follows the queue's dead-letter policy. Configure one. |

Whoever can send to the SQS queue decides what the worker reads. URIs outside
`allowed_schemes`, and outside `buckets` when that list is set, are never fetched.

## Writing your own

Subclass the contract in [doctypekit/base.py](../doctypekit/base.py), decorate it with
`@register(kind, name)`, and list its module under `plugins`. Keep the constructor free of
network calls so `dtk doctor` stays offline.
