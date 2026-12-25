"""Mock HTTP server tests: exact wire bytes/IDs/order, retries, error classification, resume, replay."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from tool_image_order.assets import classify_image_bytes
from tool_image_order.cli import main as cli_main
from tool_image_order.scoring import parse_color_answer


class _MockServer:
    def __init__(self, handler_fn) -> None:
        self.received_payloads: list[dict[str, Any]] = []
        self._handler_fn = handler_fn
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                parent.received_payloads.append(payload)
                status, body = parent._handler_fn(payload, len(parent.received_payloads))
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> "_MockServer":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()


def _decode_tool_images(payload: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Extract (call_ids_in_calls, call_ids_in_arrival, colors_in_arrival) from raw HTTP payload."""
    asst = [m for m in payload["messages"] if m["role"] == "assistant"][0]
    tools = [m for m in payload["messages"] if m["role"] == "tool"]
    call_ids = [tc["id"] for tc in asst["tool_calls"]]
    arr_ids = [tm["tool_call_id"] for tm in tools]
    arr_colors: list[str] = []
    for tm in tools:
        imgs = [b for b in tm["content"] if b.get("type") == "image_url"]
        url = imgs[0]["image_url"]["url"]
        b64 = url.split(",", 1)[1]
        color, _sha = classify_image_bytes(base64.b64decode(b64))
        arr_colors.append(color)
    return call_ids, arr_ids, arr_colors


def _target_idx_from_payload(payload: dict[str, Any]) -> int:
    q = payload["messages"][0]["content"]
    asst = [m for m in payload["messages"] if m["role"] == "assistant"][0]
    for i, tc in enumerate(asst["tool_calls"]):
        args = json.loads(tc["function"]["arguments"])
        if args["path"] in q:
            return i
    return 0


def test_parse_color_answer_strict_rules() -> None:
    assert parse_color_answer("red", "stop", "red") == ("correct", "red", None)
    assert parse_color_answer("  Blue. ", "stop", "blue") == ("correct", "blue", None)
    assert parse_color_answer("green", "stop", "red")[0] == "wrong"
    assert parse_color_answer("The color is red.", "stop", "red")[0] == "invalid_format"
    assert parse_color_answer("red or blue", "stop", "red")[0] == "invalid_format"
    assert parse_color_answer("", "stop", "red")[0] == "empty"
    assert parse_color_answer("   ", "stop", "red")[0] == "empty"
    assert parse_color_answer("", "length", "red")[0] == "truncated"
    assert parse_color_answer("re", "length", "red")[0] == "truncated"


def test_http_mock_preserves_wire_order_and_detects_positional_swap(tmp_path: Path) -> None:
    # Simulate a broken server that ignores tool_call_id and answers with v[t] (arrival index t)
    def broken_server(payload: dict[str, Any], _n: int):
        if not any(m["role"] == "tool" for m in payload["messages"]):
            return 200, {"choices": [{"message": {"content": "red"}, "finish_reason": "stop"}]}
        tools = [m for m in payload["messages"] if m["role"] == "tool"]
        if not any(
            isinstance(m.get("content"), list) and any(b.get("type") == "image_url" for b in m["content"])
            for m in tools
        ):
            return 200, {"choices": [{"message": {"content": "red"}, "finish_reason": "stop"}]}
        _cids, _aids, arr_colors = _decode_tool_images(payload)
        t = _target_idx_from_payload(payload)
        # Buggy server picks arrival index t -> v[t]!
        pred = arr_colors[t]
        return 200, {"choices": [{"message": {"content": pred}, "finish_reason": "stop"}]}

    out_dir = tmp_path / "broken_quick"
    with _MockServer(broken_server) as srv:
        # Collection mode returns 0 even with wrong answers
        rc = cli_main(
            [
                "probe",
                "--base-url",
                srv.base_url,
                "--model",
                "mock-broken",
                "--suite",
                "quick",
                "--out",
                str(out_dir),
            ]
        )
        assert rc == 0

        # Verify wire payloads actually sent reversed arrival orders (not silently sorted!)
        reversed_sent = 0
        for p in srv.received_payloads:
            tools = [m for m in p["messages"] if m["role"] == "tool"]
            if len(tools) == 2:
                cids, aids, _cols = _decode_tool_images(p)
                if aids != cids:
                    reversed_sent += 1
        assert reversed_sent >= 4  # quick has 4 reversed cases (+ 1 preflight)

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["planned"] == 8
    assert summary["overall"]["attempted"] == 8
    assert summary["overall"]["status_counts"]["correct"] == 4  # 4 ordered cases
    assert summary["overall"]["status_counts"]["wrong"] == 4    # 4 moved cases
    assert summary["overall"]["position_swap_when_moved_valid"] == {
        "numerator": 4,
        "denominator": 4,
        "value": 1.0,
    }
    assert summary["exit_code_strict"] == 1

    # Verify strict mode returns 1 on wrong answers
    rc_strict_report = cli_main(["report", "--run", str(out_dir), "--strict"])
    assert rc_strict_report == 1

    # Verify dry-run replay works offline
    mf_id = summary["minimal_failure"]["case_id"]
    rc_replay = cli_main(["replay", "--run", str(out_dir), "--case-id", mf_id, "--dry-run"])
    assert rc_replay == 0

    # Now test client_sorted control against the SAME broken server -> should pass 8/8!
    out_sorted = tmp_path / "sorted_quick"
    with _MockServer(broken_server) as srv:
        rc_sorted = cli_main(
            [
                "probe",
                "--base-url",
                srv.base_url,
                "--model",
                "mock-broken",
                "--suite",
                "quick",
                "--client-sorted",
                "--strict",
                "--out",
                str(out_sorted),
            ]
        )
        assert rc_sorted == 0

    # Compare broken vs client_sorted -> 4 fixed, 0 new failures
    cmp_out = tmp_path / "cmp.json"
    rc_cmp = cli_main(
        ["compare", "--base", str(out_dir), "--candidate", str(out_sorted), "--out", str(cmp_out)]
    )
    assert rc_cmp == 0
    diff = json.loads(cmp_out.read_text(encoding="utf-8"))
    assert diff["counts"]["fixed"] == 4
    assert diff["counts"]["new_failures"] == 0
    assert diff["counts"]["unchanged_pass"] == 4


def test_http_mock_unsupported_order_restricted_retries_and_resume(tmp_path: Path) -> None:
    # 1. Explicit rejection of tool images -> exit 3 (unsupported), accuracy N/A
    def reject_tool_images(payload: dict[str, Any], _n: int):
        for m in payload["messages"]:
            if m["role"] == "tool" and isinstance(m.get("content"), list):
                if any(b.get("type") == "image_url" for b in m["content"]):
                    return 400, {"error": {"message": "Tool message content must be a string; image_url is not supported."}}
        return 200, {"choices": [{"message": {"content": "red"}, "finish_reason": "stop"}]}

    out_unsup = tmp_path / "unsup"
    with _MockServer(reject_tool_images) as srv:
        rc = cli_main(
            [
                "probe",
                "--base-url",
                srv.base_url,
                "--model",
                "mock-text-only-tool",
                "--suite",
                "quick",
                "--out",
                str(out_unsup),
            ]
        )
        assert rc == 3
    s_unsup = json.loads((out_unsup / "summary.json").read_text(encoding="utf-8"))
    assert s_unsup["overall"]["accuracy_all"]["value"] is None
    assert s_unsup["overall"]["status_counts"]["unsupported"] == 8
    assert s_unsup["overall"]["attempted"] == 0
    assert s_unsup["overall"]["skipped_preflight"] == 8
    assert s_unsup["overall"]["rejected_after_send"] == 0
    assert s_unsup["preflight_requests"] == len(srv.received_payloads) > 0
    assert s_unsup["exit_code_strict"] == 3
    assert s_unsup["verdict"] == "unsupported"

    # 2. Strict call-order server -> exit 3 (order_restricted)
    def reject_out_of_order(payload: dict[str, Any], _n: int):
        tools = [m for m in payload["messages"] if m["role"] == "tool"]
        if len(tools) >= 2:
            asst = [m for m in payload["messages"] if m["role"] == "assistant"][0]
            if [t["tool_call_id"] for t in tools] != [tc["id"] for tc in asst["tool_calls"]]:
                return 400, {"error": {"message": "tool_call_id order must match tool_calls order"}}
        return 200, {"choices": [{"message": {"content": "red"}, "finish_reason": "stop"}]}

    out_ord = tmp_path / "order_restricted"
    with _MockServer(reject_out_of_order) as srv:
        rc = cli_main(
            [
                "probe",
                "--base-url",
                srv.base_url,
                "--model",
                "mock-strict-order",
                "--suite",
                "quick",
                "--out",
                str(out_ord),
            ]
        )
        assert rc == 3
    s_ord = json.loads((out_ord / "summary.json").read_text(encoding="utf-8"))
    assert s_ord["overall"]["status_counts"]["order_restricted"] == 8

    # 3. Transient 503 retry + mixed truncated/empty/invalid + resume
    call_counter = {"n": 0}

    def flaky_mixed_server(payload: dict[str, Any], _n: int):
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            return 503, {"error": {"message": "temporary overload"}}
        if call_counter["n"] == 2:
            return 200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
        if call_counter["n"] == 3:
            return 200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}
        if call_counter["n"] == 4:
            return 200, {"choices": [{"message": {"content": "I think it is red"}, "finish_reason": "stop"}]}
        # Otherwise answer accurately using tool_call_id
        cids, aids, acols = _decode_tool_images(payload)
        by_id = dict(zip(aids, acols))
        t = _target_idx_from_payload(payload)
        return 200, {"choices": [{"message": {"content": by_id[cids[t]]}, "finish_reason": "stop"}]}

    out_flaky = tmp_path / "flaky"
    with _MockServer(flaky_mixed_server) as srv:
        rc = cli_main(
            [
                "probe",
                "--base-url",
                srv.base_url,
                "--model",
                "mock-flaky",
                "--suite",
                "quick",
                "--skip-preflight",
                "--retry-backoff",
                "0.01",
                "--out",
                str(out_flaky),
            ]
        )
        assert rc == 0
        # Resume on same quick suite -> 0 new HTTP requests needed!
        reqs_before = len(srv.received_payloads)
        rc_res = cli_main(
            [
                "probe",
                "--base-url",
                srv.base_url,
                "--model",
                "mock-flaky",
                "--suite",
                "quick",
                "--skip-preflight",
                "--resume",
                "--out",
                str(out_flaky),
            ]
        )
        assert rc_res == 0
        assert len(srv.received_payloads) == reqs_before

    s_flaky = json.loads((out_flaky / "summary.json").read_text(encoding="utf-8"))
    sc = s_flaky["overall"]["status_counts"]
    assert sc["truncated"] == 1
    assert sc["empty"] == 1
    assert sc["invalid_format"] == 1
    assert sc["correct"] == 5
    # Verify attempts.jsonl captured the retry (9 attempts for 8 cases)
    attempts = [
        json.loads(line)
        for line in (out_flaky / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(attempts) == 9
    assert s_flaky["overall"]["attempted"] == 8
    assert s_flaky["overall"]["requests_including_retries"] == 9



def test_resume_rejects_changed_configuration_without_side_effects(tmp_path: Path) -> None:
    def answer(payload, n):
        return 200, {"choices": [{"message": {"content": "red"}, "finish_reason": "stop"}]}

    out = tmp_path / "resume"
    with _MockServer(answer) as server:
        args = ["probe", "--base-url", server.base_url, "--model", "demo",
                "--out", str(out), "--skip-preflight", "--model-revision", "revA",
                "--engine-version", "engineA"]
        assert cli_main(args) == 0
        assert len(server.received_payloads) == 8

        def snapshot():
            return {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}

        before = snapshot()
        for change in (
            ["--model-revision", "revB"], ["--engine-version", "engineB"],
            ["--frontend", "other"], ["--source-digest", "other"],
            ["--template-digest", "other"], ["--tokenizer-digest", "other"],
            ["--quantization", "other"], ["--model", "other"], ["--client-sorted"],
            ["--max-tokens", "42"], ["--seed", "42"], ["--extra-body", '{"a": 1}'],
            ["--variant", "renamed"], ["--mode", "named"], ["--run-id", "another"],
            ["--base-url", server.base_url + "/other"],
        ):
            assert cli_main([*args, "--resume", *change]) == 2, change
            assert snapshot() == before
        assert len(server.received_payloads) == 8

        path = out / "manifest.json"
        meta = json.loads(path.read_bytes())
        meta["dataset_digest"] = "a" * 64
        path.write_text(json.dumps(meta))
        altered = snapshot()
        assert cli_main([*args, "--resume", "--suite", "full"]) == 2
        assert snapshot() == altered
        assert len(server.received_payloads) == 8

        path.write_bytes(before[path])
        assert cli_main([*args, "--resume", "--suite", "full"]) == 0
        assert len(server.received_payloads) == 892
        rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
        assert len(rows) == len({r["case_id"] for r in rows}) == 892
        assert cli_main([*args, "--resume"]) == 2  # refuse to lose results on shrink
        assert len(server.received_payloads) == 892


def test_actual_rejections_are_not_preflight_skips(tmp_path: Path) -> None:
    def reject(payload, n):
        return 400, {"error": {"message": "Tool message content must be a string; image_url is not supported."}}

    with _MockServer(reject) as server:
        assert cli_main(["probe", "--base-url", server.base_url, "--model", "demo",
                         "--skip-preflight", "--out", str(tmp_path)]) == 3
        assert len(server.received_payloads) == 8
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["overall"]["attempted"] == s["overall"]["rejected_after_send"] == 8
    assert s["overall"]["skipped_preflight"] == s["preflight_requests"] == 0
    assert s["overall"]["accuracy_all"]["value"] is None


def test_partial_probe_cannot_pass_or_be_published(tmp_path: Path) -> None:
    def server(payload, n):
        return 200, {"choices": [{"message": {"content": "red"}, "finish_reason": "stop"}]}

    out = tmp_path / "run"
    with _MockServer(server) as srv:
        args = ["probe", "--base-url", srv.base_url, "--model", "mock", "--suite", "quick",
                "--out", str(out)]
        assert cli_main([*args, "--extra-body", '{"messages": []}']) == 2
        assert not srv.received_payloads
        assert cli_main(args) == 0
        path = out / "results.jsonl"
        first = next(line for line in path.read_text().splitlines() if json.loads(line)["status"] == "correct")
        path.write_text(first + "\n")
        assert cli_main(["report", "--run", str(out), "--strict"]) == 2
        pytest.importorskip("pyarrow")
        assert cli_main(["export-hf", "--run-dir", str(out), "--out", str(tmp_path / "hf")]) == 2
        assert cli_main([*args, "--resume"]) == 0
        assert len(path.read_text().splitlines()) == 8


def test_protected_request_fields_and_explicit_rejections() -> None:
    from tool_image_order.adapters.http_openai import build_chat_completions_payload, classify_http_error

    for key in ("messages", "model", "tools", "temperature", "max_tokens", "seed"):
        with pytest.raises(ValueError, match="cannot override"):
            build_chat_completions_payload(model="test", messages=[], extra_body={key: None})
    for status in (400, 422):
        for message in ("unsupported temperature", "invalid type for 'messages'", "malformed image_url"):
            assert classify_http_error(status, message)[0] == "request_error"
        assert classify_http_error(status, "multimodal preprocessing requires the Rust frontend")[0] == "unsupported"
        assert classify_http_error(status, "tool message content must be a string")[0] == "unsupported"
