import os

# Default: same pinned model and revision as registry/models/biology/hyenadna-small-32k (PR #34).
DEFAULT_MODEL = "LongSafari/hyenadna-small-32k-seqlen-hf"
DEFAULT_REVISION = "8fe770c78eb13fe33bf81501612faeddf4d6f331"

# To try another HyenaDNA size, set HYENA_MODEL (and optionally HYENA_REVISION), for example
#   HYENA_MODEL=LongSafari/hyenadna-medium-160k-seqlen-hf
# Without HYENA_REVISION the latest commit is used and recorded in embeddings_meta.json.
MODEL = os.environ.get("HYENA_MODEL", DEFAULT_MODEL)
REVISION = os.environ.get("HYENA_REVISION") or (DEFAULT_REVISION if MODEL == DEFAULT_MODEL else None)
OUT_DIR = os.environ.get("OUT_DIR", "outputs")
