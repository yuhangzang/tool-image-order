# Tool Image Order Specification (`v0.1.0`)

## 1. Problem Definition

Consider a single assistant turn issuing $k \in \{2, 3, 4\}$ parallel calls to the same tool `read_image` with distinct neutral file arguments, followed by $k$ `role="tool"` messages returning one solid-color image each. When the tool results arrive in an arbitrary permutation $p$ of the original call order, a stack that claims to support same-name parallel tool calls with image results matched by `tool_call_id` must preserve which image belongs to which call.

Two complementary contrasts are required:

1. **Fixed call-to-image binding $b$, varying arrival order $p$**: Reordering tool results while keeping every `(tool_call_id, image)` pair intact must preserve the decoded mapping from each call to its image. Valid implementations may keep `tool_call_id` visible, reorder full tool messages (text + media together), or attach explicit call-index references — byte-identical prompts are not required.
2. **Fixed arrival image sequence $v$, varying binding $b$**: If two distinct ground-truth bindings $b_1 \neq b_2$ produce the exact same model-visible text/tokens and ordered media tensor sequence, then at least one binding is information-theoretically unrecoverable from model-visible inputs.

## 2. Notation & Indexing

All indices are 0-based:

- $k \in \{2, 3, 4\}$: number of parallel `read_image` calls.
- $b[i]$: image color index ($0\ldots k-1$) truly returned for call $i$.
- $p[j]$: call index ($0\ldots k-1$) carried by the $j$-th arriving tool message.
- $v[j] = b[p[j]]$: image color index arriving in position $j$.
- $r \in \{0, \ldots, k-1\}$ (behavior track): cyclic palette rotation defining $b[i] = (i + r) \bmod k$, so every call position sees every color with equal frequency.
- $t \in \{0, \ldots, k-1\}$ (behavior track): queried target call index.
- $\text{target\_arrival} = p.\text{index}(t)$: arrival position where target call $t$'s result actually landed.
- **Ground truth** for target $t$: $\text{palette}[b[t]]$.
- **Positional-error prediction** (treating arrival slot $t$ as call $t$): $\text{palette}[v[t]]$.
- **Strata** (behavior track):
  - `ordered`: $p = (0, 1, \ldots, k-1)$
  - `moved`: $p[t] \neq t$ (equivalently $\text{target\_arrival} \neq t$)
  - `unordered_fixed`: $p \neq (0, 1, \ldots, k-1)$ and $p[t] = t$

## 3. Synthetic Assets & Leak Prevention

- **4 deterministic RGB PNGs** (`224×224`, pure solid color, zero EXIF/tEXt/iTXt/pHYs chunks):
  - `asset_0`: `red` `(220, 38, 38)`
  - `asset_1`: `blue` `(37, 99, 235)`
  - `asset_2`: `green` `(22, 163, 74)`
  - `asset_3`: `yellow` `(234, 179, 8)`
- **Neutral non-lexicographic identifiers**:
  - Default variant: filenames `("item_m4.png", "item_b9.png", "item_q2.png", "item_f7.png")`, call IDs `("call_m4v9", "call_b9k2", "call_q2x7", "call_f7n3")`.
  - Rename control (`--variant renamed`): filenames `("doc_a7.png", "doc_w5.png", "doc_d1.png", "doc_k3.png")`, call IDs `("call_a7p1", "call_w5t4", "call_d1r6", "call_k3j8")`.
  - Neither ascending nor descending lexicographic sorting matches call order across both variants.
- **Modes**:
  - `pure`: each tool message contains only the image block.
  - `named`: each tool message contains `{"type": "text", "text": "File: <filename>"}` followed by the image block.
- **Zero leakage**: `case_id`, color names, image hashes, and expected order never enter the prompt or tool arguments.

## 4. Tracks & Presets

| $k$ | Structural cases | Behavior `full` | `ordered` | `moved` | `unordered_fixed` |
|---|---:|---:|---:|---:|---:|
| 2 | 8 | 16 | 8 | 8 | 0 |
| 3 | 72 | 108 | 18 | 72 | 18 |
| 4 | 1,152 | 768 | 32 | 576 | 160 |
| **Total** | **1,232** | **892** | **58** | **656** | **178** |

- **Structural track (`1,232` cases)**: Exhaustive $(b, p)$ over both modes (`2 × Σ(k!)²`), partitioned into `64` fixed-$b$ groups and `64` fixed-$v$ groups (each of size $k!$).
- **Behavior track (`892` cases)**: Nested presets `quick` (`8`: $k=2, r=0$) $\subset$ `smoke` (`32`: all $k=2$ plus $k=4, r=0, p \in \{(0,1,2,3),(3,1,2,0)\}$) $\subset$ `full` (`892`). Total unique `case_id`s across both tracks: `2,124`.
- Behavior question: `What color is the image returned for <file>? Answer with exactly one color word.`
- Execution order is deterministically shuffled with a fixed seed (`20261225`) and stored in every case row.

## 5. Independent Oracle & Evidence Hierarchy

The structural oracle derives ground truth solely from raw neutral messages (`assistant.tool_calls`, `tool.tool_call_id`, and decoded RGB pixel bytes), never from adapter sorting logic or precomputed case labels.

Every trace declares an explicit `evidence_level`:

| Level | What is observed | What can be concluded |
|---|---|---|
| `complete` | Full end-to-end model input tokens + ordered media tensors | End-to-end structural pass or provable binding failure |
| `processor` | Real local processor/encoder rendered prompt + real ordered media list | Processor-layer pass or provable binding failure |
| `template_only` | Rendered chat-template text only (`media_order=None`) | Template ID retention & text order only; returns exit `3` (`unsupported`/insufficient evidence) for end-to-end binding |
| `simulated` | Synthetic pipeline or real template paired with a simulated media collector | Diagnostic demonstration only; **never** deployment evidence |
| `http_only` | Black-box `/v1/chat/completions` HTTP responses | Observed end-to-end behavioral accuracy & capability status; cannot by itself isolate which internal layer failed |

## 6. Scoring, Primary Statuses & Exit Codes

### Mutually Exclusive Primary Statuses

`correct` | `wrong` | `invalid_format` | `empty` | `truncated` | `unsupported` | `order_restricted` | `request_error` | `not_run`

- **Final-answer parser (`v0.1.0`)**: Inspects **only** the final answer text field (never `reasoning_content`). Any explicit length stop reason (`length`, `max_tokens`, `max_new_tokens`) is `truncated`. Empty/whitespace without length stop is `empty`. Otherwise trims whitespace, allows at most one trailing period `.`, lowercases, and requires an exact full-string match to one of `red`, `blue`, `green`, `yellow`. Any prose, explanation, or multiple color words is `invalid_format`.
- **Positional-error attribution**: `matched_position_error` is evaluated **only** when `target_moved=True` and status is `correct` or `wrong`. When `target_moved=False`, it is always `null`.
- **Paired `(k, mode, r, t)` transitions**: Groups each moved case with its matched ordered baseline to count `ordered_correct -> moved_correct`, `ordered_correct -> moved_wrong`, `ordered_correct -> moved_invalid`, and `v[t]` predictions when both are valid.

### Exit Codes (Precedence: `2 > 1 > 3 > 0`)

- `0`: Check passed (or behavior `probe` completed in default collection mode; in `--strict` mode, requires 100% supported, complete, and correct).
- `1`: Provable structural failure or (under `--strict`) wrong/invalid/empty/truncated answers.
- `2`: Invalid configuration, schema error, incomplete/missing rows, all-`request_error`, or 0-row run (0 rows never pass).
- `3`: Capability `unsupported`, `order_restricted`, or insufficient evidence (`template_only`).

## 7. Versioned Schemas

All persisted artifacts conform to JSON Schema Draft 2020-12 definitions in `schemas/`:
- `schemas/case.schema.json`
- `schemas/run.schema.json`
- `schemas/result.schema.json`
- `schemas/trace.schema.json`

## Reusing a run

Use `probe --resume` with the same output directory, endpoint and run settings to finish an interrupted selection or extend it from quick to smoke or full. Pin the model revision, engine version, quantization, frontend and tokenizer/template digests when comparing deployments. A URL alone cannot detect a server upgrade in place. A changed configuration, a narrower selection, an unverifiable legacy manifest or a change to any previous case fails with exit 2 before the next request. Use another output directory for a different deployment.

The dataset digest covers the entire planned selection, including cases still pending. The package digest is SHA-256 over a sorted list of relative POSIX paths inside the Python package. For each Python source or JSON schema, feed its UTF-8 path, a NUL byte, and the 32 raw bytes of its file SHA-256 into the hash. A supplied source digest can additionally identify a separate snapshot.

## Request accounting

Each behavior case has one result row. `attempted` counts cases with a positive attempt number. `requests_including_retries` counts their individual transport attempts. `rejected_after_send` counts attempted cases the service explicitly rejected as unsupported or order restricted. `preflight_requests` tracks capability checks separately. If preflight stops the suite, the skipped cases have `attempt=0` and are counted under `skipped_preflight`. They do not enter the accuracy denominator. When the service explicitly rejects the capability at preflight, the verdict retains that reason, accuracy is N/A and both modes exit 3. Transport or configuration failures exit 2.
