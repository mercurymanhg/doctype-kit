"""Built-in providers. Importing a module registers its providers; optional
dependencies are imported only when a provider is constructed."""
from . import local, openai_compat, aws, gcp, huggingface, pgvector  # noqa: F401
