# Writing a document type

A doc type is a folder under `doctypes/`. `dtk new <name>` creates one.

## doctype.toml

```toml
name = "invoice"          # lowercase letters, digits, underscores
version = "1.0.0"         # digits and dots
description = "Supplier invoice: parties, dates, line items and totals"
keywords = ["invoice", "bill to", "amount due"]

[llm]                     # optional: model, temperature, max_tokens, json_mode, timeout
model = "a-larger-model"

[pipeline]                # optional: overrides the global [pipeline] section
max_chars = 120000
chunk_chars = 800
embed = false
```

`[llm]` accepts only those five keys. A doc type folder cannot point documents at another
endpoint or name a credential; loading one that tries is an error.

`description` is shown to the model when it has to classify a document, so write it for
that reader. `keywords` are counted in the first 4,000 characters; the type with the
clear highest count wins without a model call.

## schema.json

A JSON Schema for the output. Three habits keep extractions honest:

- Mark a field `required` only when every document of this type has it.
- Give optional fields a nullable type, `["string", "null"]`. The model is told to answer
  null when the document does not state a value, which is how you stop it guessing.
- Set `"additionalProperties": false` so invented fields are reported.

Supported keywords: `type`, `properties`, `required`, `items`, `enum`, `pattern`,
`minimum`, `maximum`, `minLength`, `maxLength`, `minItems`, `additionalProperties: false`,
`format: date`.

## prompt.md

Explain the fields, not the output format; the kit appends the schema and the format
rules itself. Say what each field means, where it usually appears, and what to do in the
ambiguous cases you have seen. Add a rule each time `dtk eval` shows a repeated mistake.

## hooks.py (optional)

```python
def postprocess(data, document):
    """Normalise the model's answer before the schema check. Return the dict."""
    data["currency"] = (data.get("currency") or "").upper() or None
    return data

def validate(data, document):
    """Rules a schema cannot express. Return (field, message) or (field, message, "warning")."""
    if data["total"] < 0:
        return [("total", "total is negative")]
    return []
```

An issue with severity `error` (the default) sets `needs_review` on the result. A
`warning` is recorded but does not.

`validate` runs only on data that passed the schema, so it can rely on the types. A hook
that raises does not stop the pipeline: the error becomes an issue and the document goes
to review.

## examples/

Pairs of `<name>.<ext>` and `<name>.expected.json`. `dtk eval <doctype>` extracts each
input and reports the share of expected leaf fields that came back right, plus the wrong
ones by path:

```
invoice@1.0.0: 95.2%
  northwind.txt: 20/21 fields  wrong: line_items[0].amount
```

Strings compare without regard to case or surrounding spaces; numbers within 0.005.
`dtk eval --min 0.95` exits 1 below the threshold, or when a type has no examples, which
makes it usable as a CI gate when CI has a model to call.

## Improving a type

1. Add the failing document to `examples/` with the answer you expect.
2. Copy the type to a new version: `dtk new invoice --from invoice --version 1.1.0`.
3. Change the prompt, schema, rules or model in the copy.
4. Compare `dtk eval invoice@1.0.0` with `dtk eval invoice@1.1.0`.
5. Delete the old folder when the new one wins. Until then, callers can pin either.
