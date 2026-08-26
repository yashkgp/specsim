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

## The mirror is also where measured weights come from

`scripts/aws/launch.sh` loads weights from `NousResearch/Meta-Llama-3.1-8B-Instruct` too,
not only the config. Gating on `meta-llama/*` is *manual approval*, so a valid token is not
enough -- the account must have been granted access, and a sweep discovers this only after
paying to install vLLM. `python -m specsim.profile --hf-repo` sets where the bytes come
from while `--model` stays the canonical id, so a ProfileDB is still labelled
`meta-llama/Llama-3.1-8B-Instruct`.

That labelling is only honest because the mirror is architecture-identical, which is the
same assumption already relied on above, and because step timing depends on tensor shapes
rather than weight values. It would *not* be safe for anything that depends on the learned
weights: acceptance rates for a trained proposer are a property of the weights, so an
EAGLE or draft-model acceptance measurement must not be taken from a mirror without
checking it is the same checkpoint. The n-gram proposer this run uses reads only the
output text, so it is unaffected.
