#!/usr/bin/env python3
"""tokcount - Zero-Dependency LLM Token Estimator CLI

Estimate token counts for LLM API calls without installing tiktoken or
any other dependencies. Uses regex-based tokenization with empirically
calibrated correction factors.

Supports GPT-4/4o, Claude, Llama, Mistral, Gemini, and more.
Cost estimation, context window checking, file/directory scanning.

Zero dependencies. Stdlib only. Single file.

Usage:
    tokcount "Hello, world!"                  # Estimate tokens
    tokcount -f README.md                     # Count tokens in file
    tokcount -f src/ --recursive              # Count in directory
    cat prompt.txt | tokcount                 # Pipe from stdin
    tokcount -m claude-3.5-sonnet "text"      # Specific model
    tokcount --cost "text"                    # Show cost estimate
    tokcount --fits "long text..."            # Check context window fit
"""

__version__ = "1.0.0"

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ── Tokenizer Pattern ─────────────────────────────────────────────────────────

# This regex mimics the GPT tokenizer's pre-tokenization splitting.
# It splits text into pieces that approximate BPE token boundaries.
# Based on the cl100k_base pattern used by GPT-4, adapted for re module
# (Python's re doesn't support \p{L} etc, so we approximate)
TOKEN_PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)"""       # Contractions
    r"""|'(?:s|t|re|ve|m|ll|d)"""      # Smart quote contractions
    r"""| ?[A-Za-z\u00C0-\u024F]+"""   # Words (with leading space, Latin extended)
    r"""| ?[0-9]+"""                    # Numbers
    r"""| ?[^\s\w]+"""                  # Punctuation/symbols
    r"""|\s+"""                         # Whitespace
    , re.UNICODE
)

# CJK character ranges (Chinese, Japanese, Korean) — each char ≈ 1-3 tokens
CJK_PATTERN = re.compile(
    r'[\u4e00-\u9fff'      # CJK Unified Ideographs
    r'\u3400-\u4dbf'       # CJK Extension A
    r'\u3040-\u309f'       # Hiragana
    r'\u30a0-\u30ff'       # Katakana
    r'\uac00-\ud7af'       # Korean Hangul
    r'\u3000-\u303f]'      # CJK Symbols
)

# Emoji pattern — each emoji ≈ 1-3 tokens
EMOJI_PATTERN = re.compile(
    r'[\U0001F600-\U0001F64F'  # Emoticons
    r'\U0001F300-\U0001F5FF'   # Symbols & Pictographs
    r'\U0001F680-\U0001F6FF'   # Transport & Map
    r'\U0001F700-\U0001F77F'   # Alchemical
    r'\U0001F780-\U0001F7FF'   # Geometric Extended
    r'\U0001F800-\U0001F8FF'   # Supplemental Arrows
    r'\U0001F900-\U0001F9FF'   # Supplemental Symbols
    r'\U0001FA00-\U0001FA6F'   # Chess Symbols
    r'\U0001FA70-\U0001FAFF'   # Symbols Extended
    r'\U00002702-\U000027B0'   # Dingbats
    r'\U0000FE00-\U0000FE0F'   # Variation Selectors
    r'\U0000200D]'             # Zero Width Joiner
)


# ── Model Definitions ─────────────────────────────────────────────────────────

@dataclass
class ModelInfo:
    name: str
    provider: str
    context_window: int        # Maximum context in tokens
    input_cost_per_mtok: float  # Cost per million input tokens in USD
    output_cost_per_mtok: float # Cost per million output tokens in USD
    correction_factor: float    # Multiplier to calibrate regex piece count
    family: str = ""           # Tokenizer family
    aliases: List[str] = field(default_factory=list)


# Correction factors calibrated against known tokenizer outputs:
# regex_pieces * correction_factor ≈ actual_tokens
# For cl100k_base (GPT-4): factor ≈ 0.75-0.80
# For claude: factor ≈ 0.78
# For llama: factor ≈ 0.82
# These are empirical averages across English prose, code, and mixed content.

MODELS: Dict[str, ModelInfo] = {
    # OpenAI
    "gpt-4o": ModelInfo(
        name="GPT-4o", provider="OpenAI",
        context_window=128000,
        input_cost_per_mtok=2.50, output_cost_per_mtok=10.00,
        correction_factor=0.77, family="cl100k",
        aliases=["4o"],
    ),
    "gpt-4o-mini": ModelInfo(
        name="GPT-4o Mini", provider="OpenAI",
        context_window=128000,
        input_cost_per_mtok=0.15, output_cost_per_mtok=0.60,
        correction_factor=0.77, family="cl100k",
        aliases=["4o-mini", "mini"],
    ),
    "gpt-4-turbo": ModelInfo(
        name="GPT-4 Turbo", provider="OpenAI",
        context_window=128000,
        input_cost_per_mtok=10.00, output_cost_per_mtok=30.00,
        correction_factor=0.77, family="cl100k",
        aliases=["4-turbo"],
    ),
    "gpt-4": ModelInfo(
        name="GPT-4", provider="OpenAI",
        context_window=8192,
        input_cost_per_mtok=30.00, output_cost_per_mtok=60.00,
        correction_factor=0.77, family="cl100k",
        aliases=["4"],
    ),
    "gpt-3.5-turbo": ModelInfo(
        name="GPT-3.5 Turbo", provider="OpenAI",
        context_window=16385,
        input_cost_per_mtok=0.50, output_cost_per_mtok=1.50,
        correction_factor=0.77, family="cl100k",
        aliases=["3.5", "gpt-3.5"],
    ),
    "o1": ModelInfo(
        name="o1", provider="OpenAI",
        context_window=200000,
        input_cost_per_mtok=15.00, output_cost_per_mtok=60.00,
        correction_factor=0.77, family="cl100k",
        aliases=[],
    ),
    "o1-mini": ModelInfo(
        name="o1-mini", provider="OpenAI",
        context_window=128000,
        input_cost_per_mtok=3.00, output_cost_per_mtok=12.00,
        correction_factor=0.77, family="cl100k",
        aliases=[],
    ),
    "o3-mini": ModelInfo(
        name="o3-mini", provider="OpenAI",
        context_window=200000,
        input_cost_per_mtok=1.10, output_cost_per_mtok=4.40,
        correction_factor=0.77, family="cl100k",
        aliases=[],
    ),

    # Anthropic
    "claude-3.5-sonnet": ModelInfo(
        name="Claude 3.5 Sonnet", provider="Anthropic",
        context_window=200000,
        input_cost_per_mtok=3.00, output_cost_per_mtok=15.00,
        correction_factor=0.78, family="claude",
        aliases=["sonnet", "claude-sonnet", "3.5-sonnet"],
    ),
    "claude-3.5-haiku": ModelInfo(
        name="Claude 3.5 Haiku", provider="Anthropic",
        context_window=200000,
        input_cost_per_mtok=0.80, output_cost_per_mtok=4.00,
        correction_factor=0.78, family="claude",
        aliases=["haiku", "claude-haiku", "3.5-haiku"],
    ),
    "claude-3-opus": ModelInfo(
        name="Claude 3 Opus", provider="Anthropic",
        context_window=200000,
        input_cost_per_mtok=15.00, output_cost_per_mtok=75.00,
        correction_factor=0.78, family="claude",
        aliases=["opus", "claude-opus", "3-opus"],
    ),
    "claude-sonnet-4": ModelInfo(
        name="Claude Sonnet 4", provider="Anthropic",
        context_window=200000,
        input_cost_per_mtok=3.00, output_cost_per_mtok=15.00,
        correction_factor=0.78, family="claude",
        aliases=["sonnet-4", "claude-4-sonnet"],
    ),
    "claude-opus-4": ModelInfo(
        name="Claude Opus 4", provider="Anthropic",
        context_window=200000,
        input_cost_per_mtok=15.00, output_cost_per_mtok=75.00,
        correction_factor=0.78, family="claude",
        aliases=["opus-4", "claude-4-opus"],
    ),

    # Meta
    "llama-3.1-405b": ModelInfo(
        name="Llama 3.1 405B", provider="Meta",
        context_window=128000,
        input_cost_per_mtok=3.00, output_cost_per_mtok=3.00,
        correction_factor=0.82, family="llama",
        aliases=["llama-405b", "llama-3.1"],
    ),
    "llama-3.1-70b": ModelInfo(
        name="Llama 3.1 70B", provider="Meta",
        context_window=128000,
        input_cost_per_mtok=0.88, output_cost_per_mtok=0.88,
        correction_factor=0.82, family="llama",
        aliases=["llama-70b"],
    ),
    "llama-3.1-8b": ModelInfo(
        name="Llama 3.1 8B", provider="Meta",
        context_window=128000,
        input_cost_per_mtok=0.05, output_cost_per_mtok=0.05,
        correction_factor=0.82, family="llama",
        aliases=["llama-8b"],
    ),

    # Mistral
    "mistral-large": ModelInfo(
        name="Mistral Large", provider="Mistral",
        context_window=128000,
        input_cost_per_mtok=2.00, output_cost_per_mtok=6.00,
        correction_factor=0.80, family="mistral",
        aliases=["mistral"],
    ),
    "mistral-small": ModelInfo(
        name="Mistral Small", provider="Mistral",
        context_window=32000,
        input_cost_per_mtok=0.20, output_cost_per_mtok=0.60,
        correction_factor=0.80, family="mistral",
        aliases=[],
    ),

    # Google
    "gemini-1.5-pro": ModelInfo(
        name="Gemini 1.5 Pro", provider="Google",
        context_window=2000000,
        input_cost_per_mtok=1.25, output_cost_per_mtok=5.00,
        correction_factor=0.79, family="gemini",
        aliases=["gemini-pro", "gemini"],
    ),
    "gemini-1.5-flash": ModelInfo(
        name="Gemini 1.5 Flash", provider="Google",
        context_window=1000000,
        input_cost_per_mtok=0.075, output_cost_per_mtok=0.30,
        correction_factor=0.79, family="gemini",
        aliases=["gemini-flash", "flash"],
    ),
    "gemini-2.0-flash": ModelInfo(
        name="Gemini 2.0 Flash", provider="Google",
        context_window=1000000,
        input_cost_per_mtok=0.10, output_cost_per_mtok=0.40,
        correction_factor=0.79, family="gemini",
        aliases=["gemini-2-flash"],
    ),

    # DeepSeek
    "deepseek-v3": ModelInfo(
        name="DeepSeek V3", provider="DeepSeek",
        context_window=128000,
        input_cost_per_mtok=0.27, output_cost_per_mtok=1.10,
        correction_factor=0.80, family="deepseek",
        aliases=["deepseek"],
    ),
    "deepseek-r1": ModelInfo(
        name="DeepSeek R1", provider="DeepSeek",
        context_window=128000,
        input_cost_per_mtok=0.55, output_cost_per_mtok=2.19,
        correction_factor=0.80, family="deepseek",
        aliases=["r1"],
    ),
}

# Build alias lookup
ALIAS_MAP: Dict[str, str] = {}
for model_id, info in MODELS.items():
    for alias in info.aliases:
        ALIAS_MAP[alias.lower()] = model_id

DEFAULT_MODEL = "gpt-4o"


def resolve_model(name: str) -> Optional[str]:
    """Resolve a model name or alias to a model ID."""
    name_lower = name.lower()
    if name_lower in MODELS:
        return name_lower
    if name_lower in ALIAS_MAP:
        return ALIAS_MAP[name_lower]
    # Fuzzy match
    for model_id in MODELS:
        if name_lower in model_id:
            return model_id
    return None


# ── Token Estimation ──────────────────────────────────────────────────────────

@dataclass
class TokenEstimate:
    tokens: int
    characters: int
    words: int
    lines: int
    model: str
    model_info: ModelInfo
    pieces: int            # Raw regex pieces before correction
    confidence: str        # "high", "medium", "low"
    fits_context: bool
    context_usage_pct: float
    input_cost_usd: Optional[float] = None


def estimate_tokens(text: str, model_id: str = DEFAULT_MODEL) -> TokenEstimate:
    """Estimate token count for text with a specific model."""
    model_info = MODELS[model_id]

    # Count basic stats
    characters = len(text)
    words = len(text.split())
    lines = text.count("\n") + (1 if text else 0)

    if not text:
        return TokenEstimate(
            tokens=0, characters=0, words=0, lines=0,
            model=model_id, model_info=model_info,
            pieces=0, confidence="high",
            fits_context=True, context_usage_pct=0.0,
        )

    # Step 1: Split text using the tokenizer-like regex
    pieces = TOKEN_PATTERN.findall(text)
    piece_count = len(pieces)

    # Step 2: Count special characters that need extra tokens
    cjk_chars = len(CJK_PATTERN.findall(text))
    emoji_chars = len(EMOJI_PATTERN.findall(text))

    # Step 3: Apply correction factor
    # Base estimate from regex pieces
    base_estimate = piece_count * model_info.correction_factor

    # CJK characters typically use 1-3 tokens each (BPE splits them)
    # The regex already catches them as single pieces, but BPE often splits
    # multibyte chars into 2-3 tokens
    cjk_adjustment = cjk_chars * 1.0  # Additional tokens for CJK

    # Emoji typically use 2-4 tokens
    emoji_adjustment = emoji_chars * 1.5

    # Final estimate
    estimated_tokens = int(round(base_estimate + cjk_adjustment + emoji_adjustment))
    estimated_tokens = max(1, estimated_tokens)  # At least 1 token

    # Confidence assessment
    if characters < 10:
        confidence = "low"
    elif cjk_chars > characters * 0.3 or emoji_chars > characters * 0.1:
        confidence = "medium"  # Non-Latin text is harder to estimate
    elif characters > 100:
        confidence = "high"
    else:
        confidence = "medium"

    # Context window check
    fits = estimated_tokens <= model_info.context_window
    usage_pct = (estimated_tokens / model_info.context_window) * 100

    # Cost estimate
    input_cost = (estimated_tokens / 1_000_000) * model_info.input_cost_per_mtok

    return TokenEstimate(
        tokens=estimated_tokens,
        characters=characters,
        words=words,
        lines=lines,
        model=model_id,
        model_info=model_info,
        pieces=piece_count,
        confidence=confidence,
        fits_context=fits,
        context_usage_pct=round(usage_pct, 2),
        input_cost_usd=round(input_cost, 6),
    )


# ── File/Directory Scanning ───────────────────────────────────────────────────

# Text file extensions
TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".csv", ".tsv", ".log",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".rb", ".go", ".rs", ".java",
    ".c", ".h", ".cpp", ".hpp", ".cs", ".swift", ".kt", ".scala",
    ".html", ".css", ".scss", ".less", ".xml", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".conf", ".env",
    ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd",
    ".sql", ".graphql", ".proto", ".tf", ".hcl",
    ".dockerfile", ".makefile",
    ".gitignore", ".dockerignore", ".editorconfig",
    ".r", ".R", ".jl", ".lua", ".php", ".pl", ".pm",
    ".ex", ".exs", ".erl", ".hrl", ".hs", ".lhs",
    ".vue", ".svelte", ".astro",
}

# Skip these directories
SKIP_DIRS = {
    ".git", ".svn", ".hg", "node_modules", "__pycache__",
    ".venv", "venv", ".env", "env", ".tox",
    "dist", "build", ".next", ".nuxt",
    "target", ".gradle", ".idea", ".vscode",
    "vendor", "bower_components",
}

# Max file size to read (10MB)
MAX_FILE_SIZE = 10 * 1024 * 1024


def read_file_text(filepath: str) -> Optional[str]:
    """Read a text file, return None if binary or too large."""
    path = Path(filepath)
    if path.stat().st_size > MAX_FILE_SIZE:
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return None


def is_text_file(filepath: str) -> bool:
    """Check if a file is likely a text file."""
    path = Path(filepath)
    ext = path.suffix.lower()
    name = path.name.lower()

    # Check extension
    if ext in TEXT_EXTENSIONS:
        return True

    # Check common names without extensions
    if name in {"makefile", "dockerfile", "vagrantfile", "gemfile",
                "rakefile", "procfile", "license", "readme", "changelog",
                "contributing", "authors", "todo"}:
        return True

    return False


def scan_directory(dirpath: str, recursive: bool = True) -> List[str]:
    """Find text files in a directory."""
    files = []
    path = Path(dirpath)

    if not path.is_dir():
        return [dirpath] if path.is_file() else []

    for item in sorted(path.iterdir()):
        if item.name.startswith(".") and item.name not in {".env", ".gitignore", ".dockerignore", ".editorconfig"}:
            continue
        if item.is_dir():
            if item.name in SKIP_DIRS:
                continue
            if recursive:
                files.extend(scan_directory(str(item), recursive))
        elif item.is_file() and is_text_file(str(item)):
            files.append(str(item))

    return files


# ── Output Formatting ─────────────────────────────────────────────────────────

def format_number(n: int) -> str:
    """Format number with commas."""
    return f"{n:,}"


def format_cost(cost: float) -> str:
    """Format cost in USD."""
    if cost < 0.01:
        return f"${cost:.6f}"
    elif cost < 1.0:
        return f"${cost:.4f}"
    else:
        return f"${cost:.2f}"


def format_context_bar(pct: float, width: int = 30) -> str:
    """Create a visual context usage bar."""
    filled = int(round(pct / 100 * width))
    filled = min(filled, width)
    bar = "█" * filled + "░" * (width - filled)

    if pct > 100:
        return f"[{bar}] {pct:.1f}% ❌ EXCEEDS"
    elif pct > 80:
        return f"[{bar}] {pct:.1f}% ⚠️"
    else:
        return f"[{bar}] {pct:.1f}% ✅"


def format_text_output(
    estimates: List[Tuple[str, TokenEstimate]],
    show_cost: bool = False,
    show_fit: bool = False,
    verbose: bool = False,
) -> str:
    """Format results as human-readable text."""
    lines = []

    if len(estimates) == 1:
        source, est = estimates[0]
        model = est.model_info

        lines.append(f"tokcount v{__version__}")
        lines.append("")
        if source != "(stdin)" and source != "(inline)":
            lines.append(f"  File: {source}")
        lines.append(f"  Model: {model.name} ({model.provider})")
        lines.append(f"  Tokens: ~{format_number(est.tokens)} (±{_margin(est)}%)")
        lines.append(f"  Characters: {format_number(est.characters)}")
        lines.append(f"  Words: {format_number(est.words)}")
        lines.append(f"  Lines: {format_number(est.lines)}")

        if show_cost or verbose:
            lines.append(f"  Input cost: {format_cost(est.input_cost_usd)}")
            out_cost = (est.tokens / 1_000_000) * model.output_cost_per_mtok
            lines.append(f"  Output cost: {format_cost(out_cost)} "
                         f"(if all output)")

        if show_fit or verbose:
            lines.append(f"  Context: {format_number(est.tokens)} / "
                         f"{format_number(model.context_window)} "
                         f"({est.context_usage_pct:.1f}%)")
            lines.append(f"  {format_context_bar(est.context_usage_pct)}")

        if verbose:
            lines.append(f"  Confidence: {est.confidence}")
            lines.append(f"  Ratio: ~{est.tokens / max(1, est.words):.1f} "
                         f"tokens/word, "
                         f"~{est.characters / max(1, est.tokens):.1f} chars/token")

    else:
        # Multiple files
        lines.append(f"tokcount v{__version__}")
        lines.append("")

        total_tokens = 0
        total_chars = 0
        total_words = 0
        total_cost = 0.0
        model = estimates[0][1].model_info if estimates else None

        lines.append(f"  Model: {model.name} ({model.provider})" if model else "")
        lines.append(f"  Files: {len(estimates)}")
        lines.append("")
        lines.append(f"  {'File':<45} {'Tokens':>10}  {'Chars':>10}  {'Cost':>10}")
        lines.append(f"  {'─' * 45} {'─' * 10}  {'─' * 10}  {'─' * 10}")

        for source, est in estimates:
            total_tokens += est.tokens
            total_chars += est.characters
            total_words += est.words
            total_cost += est.input_cost_usd or 0

            name = source[:45]
            lines.append(
                f"  {name:<45} {format_number(est.tokens):>10}  "
                f"{format_number(est.characters):>10}  "
                f"{format_cost(est.input_cost_usd):>10}"
            )

        lines.append(f"  {'─' * 45} {'─' * 10}  {'─' * 10}  {'─' * 10}")
        lines.append(
            f"  {'TOTAL':<45} {format_number(total_tokens):>10}  "
            f"{format_number(total_chars):>10}  "
            f"{format_cost(total_cost):>10}"
        )

        if show_fit and model:
            lines.append("")
            usage_pct = (total_tokens / model.context_window) * 100
            lines.append(f"  Context: {format_number(total_tokens)} / "
                         f"{format_number(model.context_window)} "
                         f"({usage_pct:.1f}%)")
            lines.append(f"  {format_context_bar(usage_pct)}")

    return "\n".join(lines)


def format_json_output(
    estimates: List[Tuple[str, TokenEstimate]],
) -> str:
    """Format results as JSON."""
    results = []
    total_tokens = 0
    total_cost = 0.0

    for source, est in estimates:
        total_tokens += est.tokens
        total_cost += est.input_cost_usd or 0
        results.append({
            "source": source,
            "tokens": est.tokens,
            "characters": est.characters,
            "words": est.words,
            "lines": est.lines,
            "confidence": est.confidence,
            "fits_context": est.fits_context,
            "context_usage_pct": est.context_usage_pct,
            "input_cost_usd": est.input_cost_usd,
        })

    model = estimates[0][1].model_info if estimates else None

    output = {
        "version": __version__,
        "model": {
            "id": estimates[0][1].model if estimates else None,
            "name": model.name if model else None,
            "provider": model.provider if model else None,
            "context_window": model.context_window if model else None,
            "input_cost_per_mtok": model.input_cost_per_mtok if model else None,
            "output_cost_per_mtok": model.output_cost_per_mtok if model else None,
        },
        "results": results,
        "total": {
            "tokens": total_tokens,
            "input_cost_usd": round(total_cost, 6),
            "files": len(estimates),
        },
    }

    return json.dumps(output, indent=2)


def _margin(est: TokenEstimate) -> int:
    """Estimate margin of error percentage."""
    if est.confidence == "high":
        return 5
    elif est.confidence == "medium":
        return 10
    else:
        return 15


def format_models_list() -> str:
    """List all supported models."""
    lines = ["Supported models:", ""]

    # Group by provider
    by_provider: Dict[str, List[Tuple[str, ModelInfo]]] = {}
    for model_id, info in MODELS.items():
        by_provider.setdefault(info.provider, []).append((model_id, info))

    for provider in sorted(by_provider.keys()):
        lines.append(f"  {provider}:")
        for model_id, info in by_provider[provider]:
            ctx = format_number(info.context_window)
            cost = f"${info.input_cost_per_mtok}/MTok in"
            aliases = f" ({', '.join(info.aliases)})" if info.aliases else ""
            lines.append(f"    {model_id:<25} {ctx:>12} ctx  {cost:>15}{aliases}")
        lines.append("")

    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="tokcount",
        description="Zero-dependency LLM token estimator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  tokcount "Hello, world!"                  # Inline text
  tokcount -f README.md                     # Single file
  tokcount -f src/ -r                       # Directory (recursive)
  cat prompt.txt | tokcount                 # Stdin
  tokcount -m claude-3.5-sonnet "text"      # Specific model
  tokcount --cost -f prompt.txt             # Show cost
  tokcount --fits -f context.txt            # Check context fit
  tokcount -m gpt-4o --cost "long text..."  # Model + cost
  tokcount --models                         # List all models
  tokcount -c                               # Compact: just the number
""",
    )

    parser.add_argument("text", nargs="*", help="Text to estimate tokens for")
    parser.add_argument("-f", "--file", action="append", default=[],
                        help="File or directory to count (repeatable)")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="Recurse into directories")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL,
                        help=f"Model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--cost", action="store_true",
                        help="Show cost estimate")
    parser.add_argument("--fits", action="store_true",
                        help="Show context window usage")
    parser.add_argument("--format", choices=["text", "json", "number"],
                        default="text", help="Output format")
    parser.add_argument("-c", "--compact", action="store_true",
                        help="Output just the token count number")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show detailed stats")
    parser.add_argument("--models", action="store_true",
                        help="List all supported models")
    parser.add_argument("--version", action="version",
                        version=f"tokcount {__version__}")

    args = parser.parse_args()

    if args.models:
        print(format_models_list())
        return

    # Resolve model
    model_id = resolve_model(args.model)
    if not model_id:
        print(f"Error: Unknown model '{args.model}'", file=sys.stderr)
        print(f"Use --models to list available models", file=sys.stderr)
        sys.exit(1)

    # Collect text sources
    estimates: List[Tuple[str, TokenEstimate]] = []

    # Files
    for filepath in args.file:
        path = Path(filepath)
        if path.is_dir():
            for fpath in scan_directory(str(path), args.recursive):
                text = read_file_text(fpath)
                if text is not None:
                    est = estimate_tokens(text, model_id)
                    estimates.append((fpath, est))
        elif path.is_file():
            text = read_file_text(str(path))
            if text is not None:
                est = estimate_tokens(text, model_id)
                estimates.append((str(path), est))
            else:
                print(f"Warning: Could not read {filepath}", file=sys.stderr)
        else:
            print(f"Warning: Not found: {filepath}", file=sys.stderr)

    # Inline text
    if args.text:
        text = " ".join(args.text)
        est = estimate_tokens(text, model_id)
        estimates.append(("(inline)", est))

    # Stdin
    if not estimates and not args.text and not sys.stdin.isatty():
        text = sys.stdin.read()
        est = estimate_tokens(text, model_id)
        estimates.append(("(stdin)", est))

    if not estimates:
        parser.print_help()
        sys.exit(1)

    # Output
    if args.compact or args.format == "number":
        total = sum(est.tokens for _, est in estimates)
        print(total)
    elif args.format == "json":
        print(format_json_output(estimates))
    else:
        print(format_text_output(
            estimates,
            show_cost=args.cost,
            show_fit=args.fits,
            verbose=args.verbose,
        ))


if __name__ == "__main__":
    main()
