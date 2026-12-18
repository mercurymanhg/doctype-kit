# doctype-kit

A template for document parsers. You describe a document type in one folder (a JSON
Schema, a prompt, optional business rules, a few examples) and the kit turns files of
that type into validated JSON, using whichever model you point it at.

- **One folder per document type.** Copy a folder to make a new type or a new version.
- **Any model.** AWS Bedrock, Google Vertex AI, open models from Hugging Face, or anything
  that serves the OpenAI HTTP API (Ollama, vLLM, LM Studio, llama.cpp). Switching is a
  config change.
- **No required dependencies.** The core runs on the Python 3.11+ standard library. Each
  cloud or file format is an optional extra.
- **Measurable.** `dtk eval` scores a doc type against its examples, so a prompt or model
  change is a number, not an impression.

## Quick start

```bash
pip install -e '.[pdf]'

# Point it at a model. This example uses a local Ollama server.
export DTK_LLM__MODEL=<a model you have pulled>

dtk doctor                                            # check the configuration
dtk run doctypes/invoice/examples/northwind.txt       # classify, extract, validate
dtk eval invoice                                      # score against the examples
```

`dtk run` prints one result per document:

```json
{
  "document": "doctypes/invoice/examples/northwind.txt",
  "doctype": "invoice",
  "doctype_version": "1.0.0",
  "data": {"invoice_number": "NW-004217", "total": 180.0, "...": "..."},
  "issues": [],
  "needs_review": false,
  "chunks": 1,
  "trace": [{"stage": "fetch", "ms": 0.2}, {"stage": "extract", "ms": 2140.7}]
}
```

`needs_review` is true when the data broke the schema or a business rule. The pipeline
reports that instead of raising, so a bad extraction reaches a person rather than a log.
`dtk run` exits 2 when any document needs review, and 1 on an error.

## How it works

```
fetch -> parse -> classify -> extract -> validate -> index -> emit
```

| Stage | What it does | Swappable part |
|---|---|---|
| fetch | Loads the bytes from a path, `s3://` or `gs://` | fetcher |
| parse | Bytes to text: txt, html, docx, pdf; OCR for images and scans | parser |
| classify | Picks the doc type: keyword counts first, a model call only on a tie | llm |
| extract | Asks the model for JSON, applies the type's `postprocess` hook, checks the schema; retries with the errors listed | llm |
| validate | The doc type's own `hooks.py` rules, on data that passed the schema | doc type |
| index | Chunks the text, embeds it, stores the vectors (a re-run replaces the document's chunks) | embedder, store |
| emit | Delivers the result: stdout, a file, a signed webhook | sink |

The same pipeline runs from the CLI (`dtk run`), a queue worker (`dtk worker`) and an
HTTP API (`dtk serve`).

## Document types

```
doctypes/invoice/
  doctype.toml     name, version, description, classification keywords, overrides
  schema.json      the shape of the output
  prompt.md        what each field means and how to settle ambiguous cases
  hooks.py         optional: postprocess(data, document), validate(data, document)
  examples/        northwind.txt + northwind.expected.json
```

```bash
dtk new contract                              # blank template
dtk new receipt --from invoice                # copy a type and tailor it
dtk new invoice --from invoice --version 2.0.0   # a new version beside the old one
dtk doctypes
```

`invoice` resolves to the highest version; `invoice@1.0.0` pins one. Two versions can run
side by side, so you can compare them with `dtk eval invoice@1.0.0` and
`dtk eval invoice@2.0.0` before switching.

A doc type can tune the model (`model`, `temperature`, `max_tokens`, `json_mode`,
`timeout`) and the pipeline settings in its `doctype.toml`, for example a larger model for
a hard type or smaller chunks for a short one. It cannot change the provider, endpoint or
credentials: those stay in your config. See
[docs/DOCTYPES.md](docs/DOCTYPES.md).

## Choosing a model

Edit `doctypekit.toml`, or pick a profile from it:

```bash
dtk --profile aws run s3://my-bucket/in/scan.pdf
dtk --profile gcp run gs://my-bucket/in/scan.pdf
dtk --profile hf run contract.docx
```

| Where the model runs | Provider | Install |
|---|---|---|
| Local server (Ollama, vLLM, LM Studio, llama.cpp) | `openai_compat` | nothing |
| Hosted open models (Hugging Face router, other gateways) | `openai_compat` | nothing |
| In this process, from the Hugging Face Hub | `huggingface` | `.[hf]` |
| AWS Bedrock | `bedrock` | `.[aws]` |
| Google Vertex AI | `vertex` | `.[gcp]` |

Every setting inside a section can also come from the environment:
`DTK_LLM__MODEL=...` sets `llm.model`.
Secrets are never written to the config file; a section names the environment variable
that holds the key (`api_key_env`, `secret_env`, `dsn_env`).

Full provider list and settings: [docs/PROVIDERS.md](docs/PROVIDERS.md).

## Running it as a service

```bash
dtk worker                 # process documents from the queue (a folder, or SQS)
dtk serve                  # HTTP API on 127.0.0.1:8000  (needs .[api])

curl --data-binary @scan.pdf 'http://127.0.0.1:8000/process?name=scan.pdf'
```

Set `DTK_API_TOKEN` to require a bearer token. Without it the API accepts any caller, so
`dtk serve` only binds a public host (as the Docker image does) when the token is set or
you pass `--no-auth` because a gateway in front enforces access.

The worker reads whatever its queue names. The SQS queue therefore accepts only `s3://`
URIs by default, and only the buckets listed under `[queue] buckets` when you set that.
Restrict who can send to the queue as well.

Results contain document content. The `stdout` sink writes them to the process log, which
suits the CLI; for a deployed worker choose the `file` or `webhook` sink.

## Adding a provider

```python
from doctypekit.base import LLM
from doctypekit.registry import register

@register("llm", "my_model")
class MyModel(LLM):
    def complete(self, system, user, schema=None):
        return call_my_model(system, user, self.cfg["model"])
```

List the module under `plugins` in `doctypekit.toml`, then set `[llm] provider = "my_model"`.
Parsers, embedders, stores, sinks, fetchers and queues work the same way; the contracts
are in [doctypekit/base.py](doctypekit/base.py).

## What has been tested

The test suite (`python -m unittest discover -s tests`) runs the whole pipeline offline
with a scripted model. It covers the local providers, the OpenAI-compatible client against
a local HTTP server, the HTTP API, and the request shapes of the Bedrock, Textract, S3 and
SQS providers against botocore's service models.

Not yet run against a live service: Bedrock, Vertex AI, Document AI, Cloud Storage, the
in-process Hugging Face provider, Tesseract and pgvector. They are short and follow each
vendor's documented API, but treat them as unverified until you have run them once.

## Limits to know about

- Textract uses the synchronous API: images and single-page PDFs. Multi-page scans need
  the asynchronous API.
- The default `hash` embedder matches shared words, not meaning. Use a real embedding
  model for semantic search.
- The `jsonl` store scans every record on search. Use `pgvector` beyond a few thousand chunks.
- The schema validator covers the JSON Schema keywords an extraction schema normally uses
  (listed in [doctypekit/schema.py](doctypekit/schema.py)), not `$ref` or `oneOf`.
- A document longer than `pipeline.max_chars` is truncated before extraction, and one
  with more than `pipeline.max_chunks` chunks is indexed only up to that count. The result
  carries a warning in both cases.
- The pipeline indexes before it emits. If the sink fails, the chunks are already stored;
  the retry replaces them.
- The SQS queue does not extend message visibility. Set the queue's visibility timeout
  above the slowest document, or a slow one is delivered twice.
- `hooks.py` is ordinary Python and runs with the pipeline's permissions. Only load doc
  types you trust.

## License

MIT
