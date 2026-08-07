"""Multi-language detection and syntax verification.

Solves the "every kind of legacy coding language and newer ones" requirement:

* **Detection** — maps file paths/extensions (and diff headers) to a language.
* **Verification** — checks that a suggested fix parses. Tree-sitter (via
  ``tree-sitter-language-pack``, which bundles 600+ grammars incl. COBOL,
  Fortran, Pascal, VB, SQL and every mainstream modern language) does real
  syntax validation; when tree-sitter is unavailable (or a grammar is missing)
  we fall back to a comment/string-aware balanced-delimiter heuristic so no
  language is ever unsupported.

Everything degrades gracefully: missing tree-sitter never raises.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:  # tree-sitter is optional at import time
    from tree_sitter_language_pack import LanguageNotFoundError, get_parser

    _TREE_SITTER = True
except Exception:  # pragma: no cover - exercised only when dep is missing
    get_parser = None  # type: ignore[assignment]
    LanguageNotFoundError = Exception  # type: ignore[assignment,misc]
    _TREE_SITTER = False

# Display names for a curated set of languages we route to agents.
_DISPLAY: dict[str, str] = {
    "python": "Python", "javascript": "JavaScript", "typescript": "TypeScript",
    "tsx": "TypeScript (React)", "c": "C", "cpp": "C++", "csharp": "C#",
    "java": "Java", "go": "Go", "rust": "Rust", "ruby": "Ruby", "php": "PHP",
    "kotlin": "Kotlin", "swift": "Swift", "scala": "Scala", "dart": "Dart",
    "bash": "Bash", "zsh": "Zsh", "powershell": "PowerShell", "batch": "Batch",
    "cobol": "COBOL", "fortran": "Fortran", "pascal": "Pascal", "vb": "Visual Basic",
    "sql": "SQL", "postgres": "SQL (PostgreSQL)", "plsql": "PL/SQL",
    "html": "HTML", "css": "CSS", "scss": "SCSS", "json": "JSON", "yaml": "YAML",
    "toml": "TOML", "xml": "XML", "markdown": "Markdown", "dockerfile": "Dockerfile",
    "make": "Makefile",     "make": "Makefile", "cmake": "CMake", "lua": "Lua", "perl": "Perl",
    "haskell": "Haskell", "elixir": "Elixir", "erlang": "Erlang", "clojure": "Clojure",
    "julia": "Julia", "r": "R", "groovy": "Groovy", "solidity": "Solidity",
    "terraform": "Terraform", "hcl": "HCL", "proto": "Protocol Buffers",
    "graphql": "GraphQL", "vue": "Vue", "svelte": "Svelte", "zig": "Zig",
    "nim": "Nim", "d": "D", "ocaml": "OCaml", "fsharp": "F#", "matlab": "MATLAB",
    "vhdl": "VHDL", "verilog": "Verilog", "objc": "Objective-C",
    "arduino": "Arduino", "gdscript": "GDScript",
}

# Extension → tree-sitter grammar key.
_EXTENSIONS: dict[str, str] = {
    ".py": "python", ".pyi": "python", ".pyw": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "javascript", ".ts": "typescript", ".tsx": "tsx", ".mts": "typescript",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".java": "java", ".kt": "kotlin", ".kts": "kotlin",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".erb": "ruby",
    ".php": "php", ".swift": "swift", ".scala": "scala", ".dart": "dart",
    ".sh": "bash", ".bash": "bash", ".zsh": "zsh", ".fish": "fish",
    ".ps1": "powershell", ".psm1": "powershell", ".bat": "batch", ".cmd": "batch",
    ".cob": "cobol", ".cbl": "cobol", ".cobol": "cobol",
    ".f": "fortran", ".f77": "fortran", ".f90": "fortran", ".f95": "fortran",
    ".for": "fortran", ".pas": "pascal", ".pp": "pascal", ".p": "pascal",
    ".vb": "vb", ".bas": "vb", ".vbs": "vb",
    ".sql": "sql", ".pgsql": "postgres", ".plsql": "sql",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss", ".less": "less",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".xml": "xml", ".md": "markdown", ".markdown": "markdown", ".rst": "rst",
    ".lua": "lua", ".pl": "perl", ".pm": "perl", ".hs": "haskell",
    ".ex": "elixir", ".exs": "elixir", ".erl": "erlang", ".hrl": "erlang",
    ".clj": "clojure", ".cljs": "clojure", ".jl": "julia", ".r": "r",
    ".groovy": "groovy", ".sol": "solidity", ".tf": "terraform", ".hcl": "hcl",
    ".proto": "proto", ".graphql": "graphql", ".gql": "graphql",
    ".vue": "vue", ".svelte": "svelte", ".zig": "zig", ".nim": "nim",
    ".d": "d", ".ml": "ocaml", ".fs": "fsharp", ".fsx": "fsharp",
    ".m": "matlab", ".mm": "objc", ".vhd": "vhdl", ".v": "verilog",
    ".ino": "arduino", ".gd": "gdscript",
    ".dockerfile": "dockerfile",
}

# Exact filenames → language.
_FILENAMES: dict[str, str] = {
    "dockerfile": "dockerfile", "makefile": "make", "cmakelists.txt": "cmake",
    "gemfile": "ruby", "rakefile": "ruby", "go.mod": "gomod", "go.sum": "gosum",
}

_DIFF_HEADER = re.compile(r"^diff --git a/\S+ b/(\S+)")


@dataclass(frozen=True)
class LanguageInfo:
    """A detected language and how it should be verified."""

    key: str                       # tree-sitter grammar key (may be "" for unknown)
    display: str                   # human-readable name
    verified: bool = True          # True when tree-sitter grammar is available

    @property
    def prompt_ready(self) -> str:
        """Safe, LLM-facing description of this language."""
        return self.display


def display_name(key: str) -> str:
    """Return a display name for a grammar key, or the key itself."""
    return _DISPLAY.get(key, key)


def detect_language(path: str) -> LanguageInfo:
    """Detect the language of a file path (extension or exact filename)."""
    name = path.lower().rstrip("/")
    if name in _FILENAMES:
        key = _FILENAMES[name]
    else:
        key = _EXTENSIONS.get(PathExt.of(name), "")
    return _build(key)


def _build(key: str) -> LanguageInfo:
    if not key:
        return LanguageInfo(key="", display="Unknown")
    return LanguageInfo(key=key, display=display_name(key), verified=_can_parse(key))


def _can_parse(key: str) -> bool:
    if not _TREE_SITTER:
        return False
    try:
        get_parser(key)
        return True
    except (LanguageNotFoundError, Exception):  # noqa: BLE001 - any parser failure
        return False


class PathExt:
    """Small helper to extract the extension (avoids pathlib edge cases)."""

    @staticmethod
    def of(path: str) -> str:
        idx = path.rfind(".")
        if idx <= 0 or "/" in path[idx:]:
            return ""
        return path[idx:].lower()


def languages_from_diff(unified_diff: str) -> list[LanguageInfo]:
    """Return the unique languages referenced by a unified diff's headers."""
    seen: dict[str, LanguageInfo] = {}
    for line in unified_diff.splitlines():
        m = _DIFF_HEADER.match(line)
        if m and (info := detect_language(m.group(1))).key:
            seen.setdefault(info.key, info)
    return list(seen.values())


def verify_code_syntax(code_snippet: str, language_key: str) -> bool:
    """Verify ``code_snippet`` parses for ``language_key``.

    Uses tree-sitter when the grammar is available; otherwise a
    comment/string-aware balanced-delimiter heuristic. Never raises.
    """
    if not code_snippet or not code_snippet.strip():
        return False

    if _TREE_SITTER and language_key:
        try:
            parser = get_parser(language_key)
        except Exception:  # noqa: BLE001 - fall through to heuristic
            parser = None
        if parser is not None:
            try:
                tree = parser.parse(code_snippet.encode("utf-8"))
                return not _has_errors(tree)
            except Exception:  # noqa: BLE001 - fall through to heuristic
                return False

    return _balanced_delimiters_masked(code_snippet)


def _has_errors(tree) -> bool:
    """Return True when the parse tree contains any syntax error or gap."""
    if tree is None or tree.root_node is None:
        return True
    return tree.root_node.has_error


def _balanced_delimiters_masked(code: str) -> bool:
    """Heuristic structural check: brackets balanced after masking strings.

    Strings (single/double/triple quoted) and common comment forms are masked
    first so a legitimate bracket inside a string cannot fail the check.
    """
    masked = _mask_strings_and_comments(code)
    pairs = {")": "(", "]": "[", "}": "{"}
    openers = set(pairs.values())
    stack: list[str] = []
    for char in masked:
        if char in openers:
            stack.append(char)
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack


_STRING_MASK_RE = re.compile(
    r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
)
_LINE_COMMENT_RE = re.compile(r"(?:#|//|--).*$", re.MULTILINE)
_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")


def _mask_strings_and_comments(code: str) -> str:
    """Replace strings and comments with spaces (preserving line structure)."""
    masked = _STRING_MASK_RE.sub(lambda m: " " * len(m.group(0)), code)
    masked = _BLOCK_COMMENT_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = _LINE_COMMENT_RE.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def syntax_prompt_fragment(languages: list[LanguageInfo]) -> str:
    """A short prompt fragment telling agents which languages the diff uses."""
    if not languages:
        return ""
    names = ", ".join(info.display for info in languages)
    return (
        f"Detected languages in this diff: {names}.\n"
        "Anchoring is on the new-side line numbers shown in the hunks, and any "
        "suggested_fix must be syntactically valid for the language of its file."
    )


__all__ = [
    "LanguageInfo",
    "detect_language",
    "display_name",
    "languages_from_diff",
    "verify_code_syntax",
    "syntax_prompt_fragment",
    "languages_from_diff",
]
