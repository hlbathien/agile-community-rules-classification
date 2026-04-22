from __future__ import annotations

import importlib
import re
from urllib.parse import urlparse

from .security import sanitize_prompt_text

_URL_PATTERN = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_SPLIT_PATTERN = re.compile(r"[/_.\-?=&]+")
_TOKEN_PATTERN = re.compile(r"^[a-z0-9]+$")

try:
    _cleantext_clean = importlib.import_module("cleantext").clean
except Exception:  # pragma: no cover - optional dependency
    _cleantext_clean = None


def extract_url_semantics(text: object, max_urls: int = 20) -> str:
    if not isinstance(text, str):
        return ""

    tokens: list[str] = []
    seen: set[str] = set()

    for idx, match in enumerate(_URL_PATTERN.finditer(text)):
        if idx >= max_urls:
            break

        raw_url = match.group(0).rstrip(".,;!?)\"'")
        parsed = urlparse(raw_url)
        hostname = (parsed.hostname or "").lower()

        for domain_piece in hostname.split("."):
            candidate = domain_piece.strip()
            if len(candidate) <= 3:
                continue
            if not _TOKEN_PATTERN.match(candidate):
                continue
            if candidate in seen:
                continue
            seen.add(candidate)
            tokens.append(f"domain:{candidate}")

        for part in _SPLIT_PATTERN.split(f"{parsed.path} {parsed.query}".lower()):
            candidate = part.strip()
            if len(candidate) <= 3:
                continue
            if not _TOKEN_PATTERN.match(candidate):
                continue
            if candidate in seen:
                continue
            seen.add(candidate)
            tokens.append(f"path:{candidate}")

    if not tokens:
        return ""
    return "\nURL Keywords: " + " ".join(tokens)


def clean_text(text: object, max_chars: int, enable_cleantext: bool = True) -> str:
    sanitized = sanitize_prompt_text(text, max_chars=max_chars)
    if not sanitized:
        return ""

    if not enable_cleantext or _cleantext_clean is None:
        return sanitized

    return _cleantext_clean(
        sanitized,
        fix_unicode=True,
        to_ascii=True,
        lower=False,
        no_line_breaks=False,
        no_urls=True,
        no_emails=True,
        no_phone_numbers=True,
        no_numbers=False,
        no_digits=False,
        no_currency_symbols=False,
        no_punct=False,
        replace_with_url="<URL>",
        replace_with_email="<EMAIL>",
        replace_with_phone_number="<PHONE>",
        lang="en",
    )


def build_binary_input_text(
    rule: object,
    body: object,
    *,
    max_text_chars: int,
    max_urls_per_text: int,
) -> str:
    safe_rule = sanitize_prompt_text(rule, max_chars=max_text_chars)
    safe_body = sanitize_prompt_text(body, max_chars=max_text_chars)
    url_keywords = extract_url_semantics(safe_body, max_urls=max_urls_per_text)
    body_with_url = safe_body + url_keywords
    return f"{safe_rule}[SEP]{body_with_url}"


def build_semantic_prompt(subreddit: object, body: object, *, max_text_chars: int) -> str:
    safe_subreddit = sanitize_prompt_text(subreddit, max_chars=128)
    safe_body = sanitize_prompt_text(body, max_chars=max_text_chars)
    return f"r/{safe_subreddit}\nComment: {safe_body}"


def build_qwen_prompt(
    subreddit: object,
    rule: object,
    positive_1: object,
    positive_2: object,
    negative_1: object,
    negative_2: object,
    body: object,
    *,
    max_text_chars: int,
) -> str:
    safe_subreddit = sanitize_prompt_text(subreddit, max_chars=128)
    safe_rule = sanitize_prompt_text(rule, max_chars=max_text_chars)
    safe_positive_1 = sanitize_prompt_text(positive_1, max_chars=max_text_chars)
    safe_positive_2 = sanitize_prompt_text(positive_2, max_chars=max_text_chars)
    safe_negative_1 = sanitize_prompt_text(negative_1, max_chars=max_text_chars)
    safe_negative_2 = sanitize_prompt_text(negative_2, max_chars=max_text_chars)
    safe_body = sanitize_prompt_text(body, max_chars=max_text_chars)

    return (
        f"r/{safe_subreddit}\n"
        f"Rule: {safe_rule}\n\n"
        f"1) {safe_positive_1}\nViolation: Yes\n\n"
        f"2) {safe_positive_2}\nViolation: Yes\n\n"
        f"3) {safe_negative_1}\nViolation: No\n\n"
        f"4) {safe_negative_2}\nViolation: No\n\n"
        f"5) {safe_body}\n"
    )
