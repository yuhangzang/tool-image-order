# Adding an Adapter & Downstream Integration

`tool-image-order` is designed so model maintainers, processor authors, and inference-engine teams can wire their real code into the structural checker without downloading weights or running a GPU.

## 1. Model / Processor Maintainers: Python Callback

Write a small callback accepting neutral messages and returning the exact `rendered_text` (or `rendered_tokens`) and `media_order` that your processor hands to the model:

```python
from tool_image_order import assert_tool_image_order

def my_processor_callback(messages):
    # Convert neutral messages -> your processor's expected format
    # IMPORTANT: do NOT sort tool messages yourself before calling your processor!
    rendered_text, ordered_pil_images = run_my_real_processor(messages)
    return {
        "rendered_text": rendered_text,
        "media_order": ordered_pil_images,  # list of PIL Images, PNG bytes, or media dicts
        "evidence_level": "processor",
        "observed_layer": "my_processor",
    }

def test_tool_image_order():
    assert_tool_image_order(
        my_processor_callback,
        modes=("pure", "named"),
        ks=(2, 3),
        name="my_processor",
    )
```

You can also invoke any `module.path:callable` directly from the CLI:

```bash
tool-image-order check \
  --adapter my_pkg.tests.tio_adapter:my_processor_callback \
  --suite structural \
  --out build/my_processor
```

### Validating `media_order` with Different Encodings

`media_order` items are normalized by decoded RGB SHA-256 (`PIL.Image.convert("RGB").tobytes()`), so re-encoded PNG/JPEG buffers or resized lossless tensors with identical RGB pixels compare cleanly, while hidden image UUIDs, file paths, and timestamps are excluded from `visible_fingerprint`.

## 2. Inspecting a `chat_template.jinja` File

```bash
# Template-only observation (evidence_level=template_only, exits 3 because media_order is unobserved)
tool-image-order check \
  --adapter jinja:/path/to/chat_template.jinja \
  --suite structural \
  --out build/template_only

# Diagnostic simulation pairing a real Jinja template with arrival-order media (evidence_level=simulated)
tool-image-order check \
  --adapter jinja:/path/to/chat_template.jinja \
  --jinja-media arrival \
  --suite structural \
  --out build/template_sim_arrival
```

Remember: `--jinja-media arrival` produces `evidence_level="simulated"`. It demonstrates what happens **if** a serving frontend collects images in arrival order, and must never be reported as deployment evidence without checking the actual serving renderer.

## 3. Serving Engine Maintainers: Pytest Regression & Minimal PR Checklist

For vLLM, SGLang, LMDeploy, or custom OpenAI-compatible gateways:

1. Copy `examples/pytest_downstream_example.py` into your multimodal renderer test suite and replace `example_reordering_processor` with your renderer's chat-template + multimodal extraction step.
2. Verify both `variant="default"` and `variant="renamed"` (confirming no hidden dependency on lexicographic `tool_call_id` or filename ordering).
3. Before and after a fix on a live server, run:

```bash
tool-image-order probe --base-url http://127.0.0.1:8000/v1 --model MODEL --suite smoke --out build/before
# apply fix and restart server
tool-image-order probe --base-url http://127.0.0.1:8000/v1 --model MODEL --suite smoke --out build/after
tool-image-order compare --base build/before --candidate build/after
```

4. Optional control isolating client-side ordering vs server-side ordering:

```bash
tool-image-order probe --base-url http://127.0.0.1:8000/v1 --model MODEL --suite smoke --client-sorted --out build/client_sorted
```

## 4. Reporting a Configuration or Fix

Open an issue with `.github/ISSUE_TEMPLATE/reproducible-config.yml` and include:
- Exact model repo, git revision, and quantization
- Serving engine version, active frontend/renderer name, and `chat_template` SHA-256
- `tool-image-order --version` and exact CLI flags
- Sanitized `summary.json` / `report.md` excerpt (zero credentials, private logs, or internal hostnames)
