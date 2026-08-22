# Vendored HF configs

These are `config.json` snapshots, vendored so unit tests run offline with no HuggingFace
token and no network. Only architecture fields are consumed; weights are never fetched.

| specsim id | fetched from | why |
|---|---|---|
| `meta-llama/Llama-3.1-8B-Instruct` | `NousResearch/Meta-Llama-3.1-8B-Instruct` | Meta's repo is gated (HTTP 401 without a token). This is a faithful architecture mirror. |
| `meta-llama/Llama-3.3-70B-Instruct` | `unsloth/Llama-3.3-70B-Instruct` | same gating |
| `Qwen/Qwen3-32B` | upstream | public |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | upstream | public |
| `deepseek-ai/DeepSeek-V3` | upstream | public |

Fetched 2026-08-22. The two mirrored configs are used **only** for architecture
dimensions (layers, hidden size, head counts, vocab). If a mirror ever diverged from
Meta's own config in those fields it would be a bug in the mirror, but it is worth knowing
that is where they came from rather than assuming they are Meta's bytes.

`specsim explain --model <id> --show-config` prints what was parsed, so a mismatch against
a real deployment is visible rather than buried.
