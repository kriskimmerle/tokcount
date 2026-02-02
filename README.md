# tokcount

**Estimate LLM token counts without installing tiktoken.** Zero dependencies, stdlib only, single file.

Supports 23 models across OpenAI, Anthropic, Google, Meta, Mistral, and DeepSeek. Cost estimation, context window checking, file/directory scanning, pipe-friendly.

## Why?

Every token counter requires tiktoken (Rust compilation), transformers (1GB+), or API calls. tokcount uses regex-based tokenization with empirically calibrated correction factors — no deps, instant results, ±5-10% accuracy.

Good enough for:
- **Cost estimation** before API calls
- **Context window checking** — will this fit?
- **Prompt engineering** — quick iteration without API roundtrips
- **CI/CD budgets** — estimate costs for test suites
- **Codebase analysis** — how many tokens is your entire repo?

## Install

```bash
curl -o tokcount.py https://raw.githubusercontent.com/kriskimmerle/tokcount/main/tokcount.py
```

No `pip install`. No dependencies. Just Python 3.8+.

## Usage

```bash
# Inline text
tokcount "Hello, world!"

# File
tokcount -f README.md

# Directory (recursive)
tokcount -f src/ -r

# Pipe from stdin
cat prompt.txt | tokcount

# Specific model
tokcount -m claude-3.5-sonnet "your prompt here"
tokcount -m sonnet "aliases work too"

# Show cost estimate
tokcount --cost -f prompt.txt

# Check context window fit
tokcount --fits -f large-context.txt

# Verbose (all stats)
tokcount -v -f README.md

# Compact (just the number)
tokcount -c "quick count"
echo "piped" | tokcount -c

# JSON output
tokcount --format json -f src/ -r

# List all models
tokcount --models
```

## Supported Models

| Provider | Models | Context | Input Cost |
|----------|--------|---------|------------|
| **OpenAI** | GPT-4o, GPT-4o Mini, GPT-4 Turbo, GPT-4, GPT-3.5 Turbo, o1, o1-mini, o3-mini | 8K–200K | $0.15–$30/MTok |
| **Anthropic** | Claude 3.5 Sonnet, Claude 3.5 Haiku, Claude 3 Opus, Claude Sonnet 4, Claude Opus 4 | 200K | $0.80–$15/MTok |
| **Google** | Gemini 1.5 Pro, Gemini 1.5 Flash, Gemini 2.0 Flash | 1M–2M | $0.075–$1.25/MTok |
| **Meta** | Llama 3.1 405B, 70B, 8B | 128K | $0.05–$3/MTok |
| **Mistral** | Mistral Large, Mistral Small | 32K–128K | $0.20–$2/MTok |
| **DeepSeek** | DeepSeek V3, DeepSeek R1 | 128K | $0.27–$0.55/MTok |

Use aliases for convenience: `sonnet`, `opus`, `haiku`, `4o`, `mini`, `gemini`, `llama-70b`, `deepseek`, `r1`, etc.

## Accuracy

tokcount uses a regex pattern that mimics the GPT tokenizer's pre-tokenization step, then applies per-model correction factors calibrated against known tokenizer outputs.

| Content Type | Accuracy |
|--------------|----------|
| English prose | ±5% |
| Source code | ±5-8% |
| Mixed content | ±5-10% |
| CJK text | ±10-15% |
| Short text (<50 chars) | ±10-15% |

For exact counts, use the provider's tokenizer (tiktoken, anthropic-tokenizer). tokcount is for estimation — fast, offline, no deps.

## Example Output

### Single File
```
tokcount v1.0.0

  File: prompt.txt
  Model: GPT-4o (OpenAI)
  Tokens: ~2,450 (±5%)
  Characters: 12,340
  Words: 1,890
  Lines: 45
  Input cost: $0.006125
  Context: 2,450 / 128,000 (1.9%)
  [█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 1.9% ✅
```

### Directory Scan
```
tokcount v1.0.0

  Model: Claude 3.5 Sonnet (Anthropic)
  Files: 12

  File                                          Tokens       Chars        Cost
  ───────────────────────────────────────── ──────────  ──────────  ──────────
  src/main.py                                    1,245       6,780    $0.0037
  src/utils.py                                     890       4,560    $0.0027
  src/config.py                                    345       1,890    $0.0010
  ...
  ───────────────────────────────────────── ──────────  ──────────  ──────────
  TOTAL                                         15,670      82,340    $0.0470
```

## Pipe-Friendly

```bash
# Use in scripts
TOKENS=$(tokcount -c -f prompt.txt)
if [ "$TOKENS" -gt 100000 ]; then
  echo "Warning: prompt exceeds 100K tokens"
fi

# Cost estimation in CI
tokcount --format json -f tests/ -r | jq '.total.input_cost_usd'

# Compare models
for model in gpt-4o claude-3.5-sonnet gemini-1.5-pro; do
  echo "$model: $(tokcount -c -m $model -f prompt.txt) tokens"
done
```

## License

MIT
