"""Deterministic, rule-based LLM stand-in (offline mode).

When ``MOCK_LLM=true`` the agents never touch the network. This module scans the
(already scrubbed) diff with static patterns and fabricates the same structured
outputs the real models would produce: triage routing, code-review/security
findings anchored to real new-side line numbers, a PR summary, and
pseudo-embeddings for RAG.

It exists so the full pipeline, SSE dashboard, and demo work with **no API key**
configured, and so the test suite can exercise the whole orchestrator offline.
Findings are deterministic and safe; it is never used in production.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Type, TypeVar

from app.agents.schemas import (
    AgentReport,
    IssueType,
    ReviewFinding,
    RiskCategory,
    Severity,
    TriageDecision,
)
from app.core.languages import detect_language

_TModel = TypeVar("_TModel")

# ── Diff parsing ────────────────────────────────────────────────────────

_HUNK_RE = re.compile(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")


def diff_added_lines(diff: str) -> list[tuple[int, str, str]]:
    """Yield ``(new_line_number, content, file_path)`` for every added line."""
    lines: list[tuple[int, str, str]] = []
    current_file = ""
    new_line = 0
    for raw in diff.splitlines():
        if raw.startswith("diff --git"):
            current_file = ""
            new_line = 0
        elif raw.startswith("+++ "):
            m = _DIFF_FILE_RE.match(raw)
            current_file = m.group(1) if m else current_file
        elif raw.startswith("@@"):
            m = _HUNK_RE.search(raw)
            new_line = int(m.group(1)) if m else new_line
        elif raw.startswith("+"):
            content = raw[1:]
            if content.startswith("+++ "):
                continue
            lines.append((new_line, content, current_file))
            new_line += 1
        elif raw.startswith("-"):
            continue
        elif raw.startswith(" "):
            new_line += 1
    return lines


def affected_files(diff: str) -> list[str]:
    files: list[str] = []
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            files.append(raw[len("+++ b/"):])
    return files


# ── Rule engine for findings ───────────────────────────────────────────

_FINDING_RULES: list[tuple[re.Pattern[str], dict[str, Any]]] = [
    (
        re.compile(
            r"(SELECT|INSERT|UPDATE|DELETE|EXEC|EXECUTE)\b[\s\S]{0,200}?"
            r"['\"]\s*\+\s*|\+\s*['\"]|%\s*[sd]\s*%|\{0\}",
            re.IGNORECASE,
        ),
        {
            "issue_type": IssueType.SECURITY,
            "severity": Severity.HIGH,
            "title": "Possible SQL injection via string-concatenated query",
            "description": (
                "The query appears to be built by concatenating values into a SQL "
                "string. User-controlled input must be bound through parameters."
            ),
            "fix": "Use parameterized queries / prepared statements instead of string interpolation.",
            "confidence": 0.92,
        },
    ),
    (
        re.compile(
            r"(?i)(password|passwd|secret|api[_-]?key|token|private[_-]?key)"
            r"\s*[=:]\s*['\"][^'\"]{6,}['\"]"
        ),
        {
            "issue_type": IssueType.SECURITY,
            "severity": Severity.HIGH,
            "title": "Hardcoded credential detected",
            "description": "A credential appears to be hardcoded in source. Load it from "
            "environment variables or a secrets manager instead.",
            "fix": "os.environ.get('SECRET')",
            "confidence": 0.95,
        },
    ),
    (
        re.compile(r"\b(eval|exec)\s*\(", re.IGNORECASE),
        {
            "issue_type": IssueType.SECURITY,
            "severity": Severity.HIGH,
            "title": "Dynamic code execution (eval/exec)",
            "description": "Executing dynamically constructed code is dangerous if any input "
            "influences it. Prefer safe alternatives and strict validation.",
            "fix": "",
            "confidence": 0.8,
        },
    ),
    (
        re.compile(r"\b(pickle\.loads|yaml\.load\s*\(|loads\s*\(.*pickle)\b", re.IGNORECASE),
        {
            "issue_type": IssueType.SECURITY,
            "severity": Severity.HIGH,
            "title": "Unsafe deserialization",
            "description": "Deserializing untrusted data can lead to arbitrary code execution.",
            "fix": "Use a safe format (JSON) and validate input.",
            "confidence": 0.85,
        },
    ),
    (
        re.compile(r"\b(http://)", re.IGNORECASE),
        {
            "issue_type": IssueType.SECURITY,
            "severity": Severity.MEDIUM,
            "title": "Insecure HTTP URL",
            "description": "Plain HTTP can be intercepted. Use HTTPS where possible.",
            "fix": "https://",
            "confidence": 0.7,
        },
    ),
    (
        re.compile(r"^\s*except\s*:\s*$|^\s*except\s+Exception\s*:\s*pass\s*$", re.MULTILINE),
        {
            "issue_type": IssueType.MAINTAINABILITY,
            "severity": Severity.MEDIUM,
            "title": "Bare / silently swallowed exception",
            "description": "Bare excepts hide failures. Catch specific exceptions and handle "
            "or re-raise them explicitly.",
            "fix": "",
            "confidence": 0.75,
        },
    ),
    (
        re.compile(r"\bTODO\b|\bFIXME\b|\bXXX\b", re.IGNORECASE),
        {
            "issue_type": IssueType.MAINTAINABILITY,
            "severity": Severity.INFO,
            "title": "Unfinished work marker",
            "description": "A TODO/FIXME was introduced. Resolve it before merge or track it explicitly.",
            "fix": "",
            "confidence": 0.6,
        },
    ),
    (
        re.compile(r"\b(console\.log|println|System\.out\.print|debug_print)\s*\("),
        {
            "issue_type": IssueType.STYLE,
            "severity": Severity.LOW,
            "title": "Debug output left in code",
            "description": "Console/debug printing should be removed or routed through a logger.",
            "fix": "",
            "confidence": 0.65,
        },
    ),
]

# Tokens we report (abbreviated keyword hits) so the demo shows real context.
_SUMMARY_TEMPLATE = """\
## Summary
This PR was reviewed in offline (mock) mode, so the summary is deterministic.

## Key Changes
- {count} finding(s) produced by static pattern matching across {files} file(s).
- Languages detected: {languages}

## Impact & Risk
- Review quality is limited in mock mode; connect an LLM API key for full analysis.
"""


def _fabricate_finding(
    line_no: int, content: str, file_path: str, rule: dict[str, Any]
) -> ReviewFinding:
    lang = detect_language(file_path)
    language_key = lang.key or "python"
    return ReviewFinding(
        file_path=file_path or "unknown",
        line_start=line_no,
        line_end=line_no,
        issue_type=rule["issue_type"],
        severity=rule["severity"],
        title=rule["title"],
        description=rule["description"],
        suggested_fix=rule["fix"] or None,
        suggestion_language=language_key,
        confidence_score=rule["confidence"],
        agent_name="mock",
    )


# ── Public mock entrypoints ────────────────────────────────────────────


def mock_triage(diff: str, max_findings: int = 6) -> TriageDecision:
    files = affected_files(diff)
    added = diff_added_lines(diff)
    content = "\n".join(c for _, c, _ in added)
    combined = f"{content}\n{' '.join(files)}".lower()

    categories: list[RiskCategory] = []
    if any(k in combined for k in ("login", "password", "session", "token", "auth", "oauth", "jwt")):
        categories.append(RiskCategory.AUTH)
    if any(k in combined for k in ("db.", "database", "sql", "query", "execute", "select", "insert", "update")):
        categories.append(RiskCategory.DATABASE)
    if any(k in combined for k in ("/api/", "route", "endpoint", "controller", "handler")):
        categories.append(RiskCategory.API)
    if any(k in combined for k in (".css", ".html", ".jsx", ".tsx", "div", "className")):
        categories.append(RiskCategory.UI)
    if any(k in combined for k in ("test_", "_test", ".spec.", ".test.")):
        categories.append(RiskCategory.TESTS)
    if any(k in combined for k in ("requirements.txt", "package.json", "go.mod", "pom.xml", "dockerfile")):
        categories.append(RiskCategory.DEPENDENCY)
    if not categories:
        categories.append(RiskCategory.OTHER)

    meaningful = [c for c in (c.strip() for _, c, _ in added if c.strip())]
    is_trivial = not meaningful or all(c.startswith(("#", "//", "/*", "*", "--", ";")) for c in meaningful)

    security_hit = any(
        rule.search(content)
        for rule, _ in _FINDING_RULES[:5]
    )

    return TriageDecision(
        categories=categories,
        requires_security_review=bool(security_hit),
        requires_code_review=not is_trivial,
        is_trivial=is_trivial,
        rationale=(
            "Mock triage: " + ("trivial/formatting change." if is_trivial
                               else f"routed across {', '.join(categories)}.")
        ),
        affected_files=files,
    )


def mock_report(diff: str, agent: str, max_findings: int = 6) -> AgentReport:
    findings: list[ReviewFinding] = []
    added = diff_added_lines(diff)
    seen: set[tuple[str, int, str]] = set()

    def _report(finding: ReviewFinding) -> None:
        key = (finding.file_path, finding.line_start, finding.issue_type.value)
        if key in seen or len(findings) >= max_findings:
            return
        seen.add(key)
        finding.agent_name = agent
        findings.append(finding)

    for line_no, content, file_path in added:
        for pattern, rule in _FINDING_RULES:
            if pattern.search(content):
                _report(_fabricate_finding(line_no, content, file_path, rule))

    if agent == "security":
        findings = [f for f in findings if f.issue_type is IssueType.SECURITY]

    summary = (
        f"{agent}: {len(findings)} finding(s) in mock mode. "
        "Patterns flagged: " + (", ".join(f.title.split(':')[0] for f in findings) or "none") + "."
    )
    return AgentReport(agent_name=agent, findings=findings, summary=summary)


def mock_summary(diff: str, languages: list[str]) -> str:
    files = affected_files(diff)
    count = len(diff_added_lines(diff))
    return _SUMMARY_TEMPLATE.format(
        count=count,
        files=len(files) or 1,
        languages=", ".join(languages) or "unknown",
    )


def mock_embed(texts: list[str], dimensions: int) -> list[list[float]]:
    """Deterministic pseudo-embeddings: stable per text, zero-cost, offline."""
    out: list[list[float]] = []
    for text in texts:
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
        vector = [
            (((seed * (i + 1)) % 9973) - 4986) / 5000.0 for i in range(dimensions)
        ]
        out.append(vector)
    return out


def mock_usage(prompt_chars: int, completion_chars: int) -> "TokenUsage":
    from app.core.llm import TokenUsage

    return TokenUsage(
        prompt_tokens=max(10, prompt_chars // 4),
        completion_tokens=max(5, completion_chars // 4),
        total_tokens=max(15, (prompt_chars + completion_chars) // 4),
    )


def mock_structured(model: str, schema: Type[_TModel], user_content: str) -> _TModel:
    """Build a deterministic instance of ``schema`` from ``user_content`` (a diff)."""
    if schema is TriageDecision:
        return mock_triage(user_content)  # type: ignore[return-value]
    if schema is AgentReport:
        agent = "security" if "SECURITY" in model.upper() else "code_reviewer"
        return mock_report(user_content, agent=agent)  # type: ignore[return-value]
    # Unknown schema: return a default instance.
    return schema()  # type: ignore[return-value]
