"""Stable keys shared by database maintenance and experience records."""
import hashlib


def answer(q):
    return q.get("answer") or (q.get("masked_tokens") or [""])[0]


def normalize(text):
    return " ".join(text.casefold().split())


def prompt_id(q):
    return hashlib.sha256(normalize(" ".join(q["context_tokens"])).encode()).hexdigest()


def media(q):
    return any(q.get(k) for k in ("audio", "image", "generate", "media_target"))


def label_key(q):
    """Identify the exact prompt/answer pair even if a new import changes its ID."""
    return hashlib.sha256((prompt_id(q)+"|"+normalize(answer(q))).encode()).hexdigest()
