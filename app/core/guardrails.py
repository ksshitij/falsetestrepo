"""Deterministic guardrails: input sanitization and output verification.

These run *before* and *after* the LLM agents and require no model calls:

* ``scrub_secrets_and_pii`` — Gitleaks-style regex redaction of credentials
  from git diffs before they ever reach an LLM endpoint.
* ``verify_ast_syntax`` — parse a suggested code fix to guarantee it is
  syntactically valid before it is posted back to a PR.
* ``line_range_exists`` — hallucination check that a suggested line range
  actually falls within the changed hunks of the diff.
* ``wrap_untrusted`` — encapsulate untrusted PR content in strict delimiters.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

# ── Secret / PII scrubbing ─────────────────────────────────────────────

_REDACTION = "«REDACTED:{label}»"


@dataclass(frozen=True)
class _SecretRule:
    label: str
    pattern: re.Pattern[str]


# Order matters: multi-line blocks (private keys) are matched before line rules.
_SECRET_RULES: tuple[_SecretRule, ...] = (
    _SecretRule(
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"
            r".*?-----END (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    _SecretRule("AWS_ACCESS_KEY_ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    _SecretRule(
        "AWS_SECRET_ACCESS_KEY",
        re.compile(
            r"(?i)aws_secret_access_key\s*[=:]\s*['\"]?([A-Za-z0-9/+=]{40})['\"]?"
        ),
    ),
    _SecretRule(
        "JWT",
        re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"),
    ),
    _SecretRule(
        "GITHUB_TOKEN",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b"),
    ),
    _SecretRule(
        "OPENAI_KEY",
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    ),
    _SecretRule(
        "SLACK_TOKEN",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    ),
    _SecretRule(
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
)


def scrub_secrets_and_pii(text: str) -> str:
    """Redact credentials and PII from ``text`` using deterministic regex rules.

    Applied to every git diff before it is forwarded to an LLM so that secrets
    never leave the trust boundary. For ``AWS_SECRET_ACCESS_KEY`` only the
    captured value is redacted, preserving the surrounding assignment context.
    """
    if not text:
        return text

    scrubbed = text
    for rule in _SECRET_RULES:
        replacement = _REDACTION.format(label=rule.label)
        if rule.pattern.groups:
            scrubbed = rule.pattern.sub(
                lambda m, _r=replacement: m.group(0).replace(m.group(1), _r),
                scrubbed,
            )
        else:
            scrubbed = rule.pattern.sub(replacement, scrubbed)
    return scrubbed


# ── AST syntax verification ────────────────────────────────────────────

_PY_LANGUAGES = {"python", "py", "python3"}


def verify_ast_syntax(code_snippet: str, language: str) -> bool:
    """Return ``True`` if ``code_snippet`` is syntactically valid for ``language``.

    Delegates to :mod:`app.core.languages` so every supported language is
    verified with tree-sitter where a grammar is available, and falls back to a
    comment/string-aware balanced-delimiter heuristic otherwise. Never raises.
    """
    from app.core import languages

    if language in _PY_LANGUAGES:
        language = "python"
    return languages.verify_code_syntax(code_snippet, language)


def _balanced_delimiters(code: str) -> bool:
    """Heuristic structural check for non-Python snippets: balanced brackets."""
    pairs = {")": "(", "]": "[", "}": "{"}
    openers = set(pairs.values())
    stack: list[str] = []
    for char in code:
        if char in openers:
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


# ── Hallucination / line-range verification ────────────────────────────

_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(?P<start>\d+)(?:,(?P<count>\d+))? @@")


def changed_line_ranges(unified_diff: str) -> list[tuple[int, int]]:
    """Extract the ``(start, end)`` line ranges touched on the new side of a diff."""
    ranges: list[tuple[int, int]] = []
    for line in unified_diff.splitlines():
        match = _HUNK_HEADER.match(line)
        if match:
            start = int(match.group("start"))
            count = int(match.group("count") or "1")
            ranges.append((start, start + max(count, 1) - 1))
    return ranges


def line_range_exists(unified_diff: str, line_start: int, line_end: int) -> bool:
    """Verify a suggested ``[line_start, line_end]`` overlaps a changed hunk.

    Guards against agents inventing line numbers that are not present in the PR.
    """
    if line_start <= 0 or line_end < line_start:
        return False
    for hunk_start, hunk_end in changed_line_ranges(unified_diff):
        if line_start <= hunk_end and line_end >= hunk_start:
            return True
    return False


# ── Prompt-injection containment ───────────────────────────────────────

def wrap_untrusted(content: str, tag: str = "untrusted_code_diff") -> str:
    """Encapsulate untrusted PR content in strict delimiters for prompts.

    Any existing occurrence of the delimiter inside ``content`` is neutralized
    so a crafted diff cannot forge a closing tag and escape the sandbox.
    """
    safe = content.replace(f"</{tag}>", f"<\\/{tag}>").replace(f"<{tag}>", f"<\\{tag}>")
    return f"<{tag}>\n{safe}\n</{tag}>"


__all__ = [
    "scrub_secrets_and_pii",
    "verify_ast_syntax",
    "changed_line_ranges",
    "line_range_exists",
    "wrap_untrusted",
]
