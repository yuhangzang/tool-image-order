# Verified Results (`v0.1.0`)

All tables below are generated programmatically from schema-validated `results.jsonl` files.
Results are compared strictly by **model revision × template × engine × frontend × request format** — never collapsed into a single model leaderboard score.

## 1. Synthetic Validator Controls (`1,232` Structural Cases)

These runs verify the test harness itself (`evidence_level=simulated` / `template_only`). They are **not** deployment evidence.

| Adapter | Evidence Level | `pure` | `named` | Fixed-`v` Collision-Free | Exit |
|---|---|---|---|---|---:|
| `drop-id` | `simulated` | `fail` | `pass` | pure `0/32`, named `32/32` | `1` |
| `keep-id` | `simulated` | `pass` | `pass` | pure `32/32`, named `32/32` | `0` |
| `reference` | `simulated` | `pass` | `pass` | pure `32/32`, named `32/32` | `0` |
| `split-order` | `simulated` | `fail` | `fail` | pure `0/32`, named `0/32` | `1` |
| `template-only` | `template_only` | `unsupported` | `unsupported` | pure `0/32`, named `0/32` | `3` |
| `wrong-map` | `simulated` | `fail` | `fail` | pure `32/32`, named `32/32` | `1` |

## 2. Offline Real Model Template & Processor Checks (`1,232` Structural Cases)

- `processor`: real upstream encoder/processor producing both rendered text and real media order.
- `template_only`: real upstream `chat_template.jinja` without media observation (exit `3` — never over-attributed).
- `simulated`: real upstream `chat_template.jinja` paired with a simulated arrival-order media collector (diagnostic only).

| Model (Rev) | Component / Path | Evidence Level | `pure` | `named` | Fixed-`v` Collision-Free | Exit |
|---|---|---|---|---|---|---:|
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea`) | `chat_template.jinja + arrival_media (simulates HfRenderer without image_order)` | `simulated` | `fail` | `fail` | pure `0/32`, named `0/32` | `1` |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea`) | `DeepSeek-V4.1 encode_messages(return_multi_modal_data=True)` | `processor` | `pass` | `pass` | pure `32/32`, named `32/32` | `0` |
| `zai-org/GLM-5.3-Flash` (`3f1971b7b5f7`) | `chat_template.jinja + arrival_media (simulates HfRenderer split-order)` | `simulated` | `fail` | `fail` | pure `0/32`, named `0/32` | `1` |
| `zai-org/GLM-5.3-Flash` (`3f1971b7b5f7`) | `chat_template.jinja (text_only)` | `template_only` | `unsupported` | `unsupported` | pure `0/32`, named `0/32` | `3` |
| `thinkingmachines/Inkling-2-Mini` (`5703cc202c34`) | `chat_template.jinja + arrival_media` | `simulated` | `fail` | `pass` | pure `0/32`, named `32/32` | `1` |
| `thinkingmachines/Inkling-2-Mini` (`5703cc202c34`) | `chat_template.jinja (text_only)` | `template_only` | `unsupported` | `unsupported` | pure `0/32`, named `0/32` | `3` |
| `Qwen/Qwen4-35B-A3B` (`849378c8db0d`) | `tokenizer-compat/chat_template.jinja + arrival_media` | `simulated` | `fail` | `pass` | pure `0/32`, named `32/32` | `1` |
| `Qwen/Qwen4-35B-A3B` (`849378c8db0d`) | `tokenizer-compat/chat_template.jinja (text_only)` | `template_only` | `unsupported` | `unsupported` | pure `0/32`, named `0/32` | `3` |
| `Qwen/Qwen4-35B-A3B` (`849378c8db0d`) | `Qwen4VLProcessor.normalize_messages` | `processor` | `pass` | `pass` | pure `32/32`, named `32/32` | `0` |

## 3. Measured Open-Source Model & Serving Runs (`behavior` Track)

The suite column counts attempted cases out of planned cases. Preflight requests are separate. A preflight rejection skips the benchmark and has no accuracy score. Moved means the queried image changed position. Each comparison applies only to the listed configurations.

| Model (Rev) | Engine | Frontend / Path | Suite (attempted/planned) | `pure` Ordered | `pure` Moved | `named` Ordered | `named` Moved | `v[t]` Swap (Moved Valid) | Ordered-OK -> Moved-Wrong | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` (`849378c8db`) | `transformers==5.27.1` | `tokenizer-compat/chat_template.jinja + arrival-order images` | `full` (892/892) | 100.0% (29/29) | 0.0% (0/328) | 100.0% (29/29) | 100.0% (328/328) | 50.0% (328/656) | 328/656 | `processor` |
| `Qwen/Qwen4-35B-A3B` (`849378c8db`) | `transformers==5.27.1` | `Qwen4VLProcessor.apply_chat_template (native Python encoder)` | `full` (892/892) | 100.0% (29/29) | 100.0% (328/328) | 100.0% (29/29) | 100.0% (328/328) | 0.0% (0/656) | 0/656 | `processor` |
| `zai-org/GLM-5.3-Flash` (`3f1971b7b5`) | `vLLM 0.33.0` | `Python HfRenderer (VLLM_USE_RUST_FRONTEND=0)` | `full` (892/892) | 79.3% (23/29) | 11.0% (36/328) | 79.3% (23/29) | 5.5% (18/328) | 71.4% (436/611) | 375/468 | `http_only` |
| `thinkingmachines/Inkling-2-Mini` (`5703cc202c`) | `vLLM 0.35.0` | `vLLM v0.35.0 default (InklingRenderer) (client_sorted control)` | `full` (892/892) | 100.0% (29/29) | 100.0% (328/328) | 100.0% (29/29) | 100.0% (328/328) | 0.0% (0/656) | 0/656 | `http_only` |
| `thinkingmachines/Inkling-2-Mini` (`5703cc202c`) | `vLLM 0.35.0` | `vLLM v0.35.0 default (InklingRenderer)` | `full` (892/892) | 100.0% (29/29) | 0.0% (0/328) | 100.0% (29/29) | 89.0% (292/328) | 52.9% (328/620) | 328/656 | `http_only` |
| `zai-org/GLM-5.3-Flash` (`3f1971b7b5`) | `vLLM 0.35.0` | `Python api_server on vLLM v0.35.0 (multimodal prohibited -> HTTP 400)` | `full` (0/892) | N/A | N/A | N/A | N/A | N/A | N/A | `http_only` |
| `zai-org/GLM-5.3-Flash` (`3f1971b7b5`) | `vLLM 0.35.0` | `Rust Glm5NextChatRenderer (VLLM_USE_RUST_FRONTEND=1 vllm serve)` | `full` (892/892) | 65.5% (19/29) | 50.3% (165/328) | 79.3% (23/29) | 70.7% (232/328) | 13.1% (82/624) | 38/427 | `http_only` |

## 4. Artificial / Simulated Behavior Controls (Non-Default Diagnostics)

These runs intentionally construct a split-order or simulated path on real weights for mechanistic verification and must **not** be read as default serving behavior.

| Model (Rev) | Engine | Control Path | Suite (attempted/planned) | `pure` Ordered | `pure` Moved | `named` Ordered | `named` Moved | `v[t]` Swap (Moved Valid) | Ordered-OK -> Moved-Wrong | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` (`849378c8db`) | `transformers==5.27.1` | `artificial_split_control (native reordered text + arrival images)` | `smoke` (32/32) | 100.0% (8/8) | 0.0% (0/6) | 100.0% (8/8) | 0.0% (0/6) | 100.0% (12/12) | 12/12 | `simulated` |
