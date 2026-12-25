<p align="center">
  <img src="docs/assets/mark.svg" width="88" alt="">
</p>
<h1 align="center">Tool Image Order</h1>
<p align="center"><strong>When images arrive out of order, can your model still match them to the right tool calls?</strong></p>
<p align="center">A regression suite for multimodal tool calling. Test a processor on CPU, probe a running server, or add a check to your model’s CI.</p>

<p align="center">
  <a href="https://huggingface.co/datasets/yuhangzang/tool-image-order"><img src="https://img.shields.io/badge/Dataset-2%2C124_cases-00866F?logo=huggingface&amp;labelColor=4B5563" alt="Hugging Face · 2,124 cases"></a>
  <a href="#results"><img src="https://img.shields.io/badge/Behavior-892_cases-00866F?labelColor=4B5563" alt="892 behavioral tests"></a>
  <a href="#test-a-processor"><img src="https://img.shields.io/badge/Structural-1%2C232_cases-00866F?labelColor=4B5563" alt="1,232 structural tests"></a>
  <a href="https://github.com/yuhangzang/tool-image-order/actions/workflows/ci.yml"><img src="https://github.com/yuhangzang/tool-image-order/actions/workflows/ci.yml/badge.svg" alt="Offline CPU tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-456588?labelColor=4B5563" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="https://huggingface.co/datasets/yuhangzang/tool-image-order">Dataset</a> ·
  <a href="docs/adding-an-adapter.md">Add an adapter</a> ·
  <a href="docs/specification.md">Specification</a>
</p>

An agent calls `read_image` four times in parallel. The first file is red. Its tool result arrives last, with the correct `tool_call_id`. Ask for the color of that file and **Inkling-2-Mini answers yellow**, the color of the first image to arrive.

<p align="center">
  <img src="docs/assets/four-calls.svg" width="100%" alt="The four results arrive in order 4, 2, 3, 1. Inkling-2-Mini answers yellow for the first file. Restoring call order changes the answer to red.">
</p>

On vLLM 0.35.0, the same endpoint got **29/29** image-only questions right in call order. Shuffle the results but leave the queried image in place and it still got **89/89** right. Move the queried image and it got **0/328** right. Every answer matched the color in the file’s original slot.

We then used `tool_call_id` to put whole tool messages back in call order before sending them. **The same endpoint got 328/328 right.** [Inspect the example and both predictions on Hugging Face.](https://huggingface.co/datasets/yuhangzang/tool-image-order#one-case-two-answers)

## Quick start

Requires Python 3.11+. The offline tests run without model weights or a GPU.

```bash
git clone https://github.com/yuhangzang/tool-image-order.git
cd tool-image-order
python -m pip install -e '.[test]'
```

### Probe a server

Use a Chat Completions endpoint that accepts images in `role="tool"` messages. Replace `MODEL` with the served model name. The quick suite sends five capability checks followed by eight test cases if the endpoint supports them.

```bash
tool-image-order probe --base-url http://127.0.0.1:8000/v1 \
  --model MODEL --suite quick --out build/arrival

tool-image-order probe --base-url http://127.0.0.1:8000/v1 \
  --model MODEL --suite quick --client-sorted --out build/sorted

tool-image-order compare --base build/arrival --candidate build/sorted
```

Open `build/arrival/report.md` for the first failure. If the two runs disagree, inspect how your stack pairs image placeholders with image bytes. To print a two-image request without contacting the server, run

```bash
tool-image-order replay --run build/arrival --case-id beh_k2_pure_r0_t0_p10 --dry-run
```

Use `--suite smoke` for 32 cases or `--suite full` for all 892. With the [same pinned configuration](docs/specification.md#reusing-a-run), add `--resume` to extend an existing run. **Use `--strict` in CI.** By default the probe can exit successfully after recording wrong answers. Strict mode returns `1` for answer failures, `2` for execution errors or incomplete runs, and `3` for unsupported inputs or order restrictions.

### Test a processor

Run the [example processor test](examples/pytest_downstream_example.py), then replace its callback with your own processor. Return the text or tokens and the ordered images that actually reach the model.

```bash
python -m pytest -q examples/pytest_downstream_example.py
```

The structural suite checks two things across **1,232 cases** with two, three or four calls.

- **Change the arrival order.** Keep each image with its call ID. The processor should preserve which file each image belongs to.
- **Change the call IDs.** Hold the arriving pixels fixed. If two different file assignments produce identical text and media inputs, the model has no way to tell them apart.

To see the checker catch a bug locally, run the two built-in controls. The second command intentionally exits with code `1`.

```bash
tool-image-order check --adapter reference --suite structural --out build/reference
tool-image-order check --adapter drop-id --suite structural --out build/drop-id
```

## Results

Each row covers the same **892** questions. Each tool returns either an image alone (`pure`) or the filename alongside the image (`named`). The two middle columns count correct answers when the queried image moved. The last column includes every question, including invalid and truncated responses.

| Model | Inference path | Image only, moved | With filename, moved | All cases |
|:--|:--|--:|--:|--:|
| Inkling-2-Mini | vLLM 0.35.0 · default | 0/328 | 292/328 | 528/892 |
| Inkling-2-Mini | Same server · client restores call order | **328/328** | **328/328** | **892/892** |
| Qwen4-35B-A3B | Transformers 5.27.1 · compatibility Jinja template + images in arrival order | 0/328 | **328/328** | 564/892 |
| Qwen4-35B-A3B | Transformers 5.27.1 · native `Qwen4VLProcessor` | **328/328** | **328/328** | **892/892** |
| GLM-5.3-Flash | vLLM 0.33.0 · Python `HfRenderer` | 36/328 | 18/328 | 216/892 |
| GLM-5.3-Flash | vLLM 0.35.0 · Rust `Glm5NextChatRenderer` | 165/328 | 232/328 | 544/892 |

**A filename can hide the problem.** Qwen4’s compatibility path answered every moved question correctly when the filename was present. Remove that text and every answer followed arrival position. The native processor passed both variants.

**An endpoint can fail for other reasons.** Inkling’s 36 missed filename cases all hit the output limit. Both GLM configurations also made errors in call order, and both the engine version and frontend changed between runs. The vLLM 0.35.0 Python frontend rejected multimodal input during preflight, so it has no score.

These tests replay synthetic tool histories. They isolate image handling after the calls have been made. An HTTP result alone cannot identify which component lost the association. See [pinned revisions and controls](docs/results.md), [individual predictions](https://huggingface.co/datasets/yuhangzang/tool-image-order/viewer/results/test) and [limitations](docs/limitations.md).

## Fixing a mismatch

1. Match each result’s `tool_call_id` to the corresponding entry in the assistant’s `tool_calls` list. Parallel calls can share the same function name.
2. If your renderer expects call order, move the **whole message** before extracting media. Reordering only the text can leave an image placeholder pointing at the wrong pixels.
3. Run the image-only cases again. Keep the filename cases as a separate control.

## Contributing

If you maintain a model, processor or serving engine, [share a reproducible result](https://github.com/yuhangzang/tool-image-order/issues/new?template=reproducible-config.yml) with the model revision, frontend, engine version and a failing case ID. A before-and-after run on the same cases is particularly useful. Please use synthetic inputs and [omit credentials and raw server logs](CONTRIBUTING.md).

## Citation

```bibtex
@software{zang2026toolimageorder,
  author  = {Yuhang Zang},
  title   = {Tool Image Order: Regression Suite for Out-of-Order Multimodal Parallel Tool Results},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/yuhangzang/tool-image-order}
}
```

Released under the [Apache License 2.0](LICENSE).
