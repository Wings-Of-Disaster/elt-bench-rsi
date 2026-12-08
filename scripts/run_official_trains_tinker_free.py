#!/usr/bin/env python3
"""Run the original trains task on MotherDuck with the fixed free Tinker model."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
from urllib.parse import parse_qs, urlsplit

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


class FreeTinkerClient:
    model = MODEL

    def __init__(self, service, output, *, max_tokens=4096, seed=127):
        from tinker_cookbook import renderers, tokenizer_utils
        self.output, self.max_tokens, self.seed = output, max_tokens, seed
        self.calls = self.native_calls = 0
        self.client = service.create_lora_training_client(MODEL, rank=16).result()
        self.info = self.client.get_info()
        if self.info.model_data.model_name != MODEL:
            raise RuntimeError("Server did not return the fixed free model")
        self.sampler = self.client.save_weights_and_get_sampling_client(kind="snapshot").result()
        self.renderer = renderers.get_renderer("tml_v0", tokenizer_utils.get_tokenizer(MODEL))

    def complete(self, messages):
        import tinker
        from elt_rlvr.model_actions import decode_model_action, text_content
        prompt = self.renderer.build_generation_prompt(messages)
        if prompt.length + self.max_tokens > 65536:
            raise RuntimeError("Free model context budget exceeded")
        response = self.sampler.sample(prompt, num_samples=1,
            sampling_params=tinker.SamplingParams(max_tokens=self.max_tokens,
                stop=self.renderer.get_stop_sequences(), temperature=0.0,
                seed=self.seed + self.calls)).result()
        sequence = response.sequences[0]
        message, termination = self.renderer.parse_response(sequence.tokens)
        self.calls += 1
        finish = str(sequence.stop_reason)
        if finish == "stop":
            try:
                action = decode_model_action(message)
                content = json.dumps(action)
                self.native_calls += int(bool(message.get("tool_calls")))
            except (ValueError, TypeError):
                content = text_content(message)
        else:
            content = text_content(message)
        record = {"call": self.calls, "sequence_id": sequence.sequence_id,
            "tokens": sequence.tokens, "logprobs": sequence.logprobs,
            "decoded_text": text_content(message), "stop_reason": finish,
            "native_tool_call": bool(message.get("tool_calls")),
            "executed_action_text": content, "prompt_tokens": prompt.length}
        with (self.output / "raw_generations.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps({"event": "model_action", "call": self.calls,
            "native_tool_call": record["native_tool_call"], "stop_reason": finish}), flush=True)
        return content, finish


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--key-file", type=Path)
    p.add_argument("--motherduck-credentials-file", type=Path)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--source-receipt", type=Path, required=True)
    p.add_argument("--benchmark-root", type=Path, default=ROOT / "vendor/ELT-Bench")
    p.add_argument("--gold-root", type=Path, default=ROOT / "vendor/ground_truth/gt_snowflake")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-turns", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--semantic-review", action="store_true")
    return p


def main():
    a = parser().parse_args()
    if not 1 <= a.max_turns <= 96 or not 1 <= a.max_tokens <= 8192:
        raise ValueError("Invalid execution bounds")
    receipt = json.loads(a.source_receipt.read_text())
    raw = a.raw_root.resolve()
    if hashlib.sha256((raw / "trains.sqlite").read_bytes()).hexdigest() != receipt["database_sha256"]:
        raise ValueError("Original source database hash changed")
    for item in receipt["exports"]:
        if hashlib.sha256((raw / Path(item["path"]).name).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Original source export hash changed")
    if not a.execute:
        print(json.dumps({"status": "prepared_no_network", "model": MODEL,
            "source_hashes_verified": True, "credential_reads": 0}))
        return 0
    if not a.key_file or not a.motherduck_credentials_file:
        raise ValueError("Explicit private credential-file paths are required")
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        if os.environ.get(key):
            raise RuntimeError("Run without proxy environment variables")
    api_key = a.key_file.read_text().strip().strip("\"'")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{16,}", api_key):
        raise ValueError("Invalid private key format")
    os.environ["TINKER_API_KEY"] = api_key
    del api_key
    os.environ["MOTHERDUCK_CREDENTIALS_FILE"] = str(a.motherduck_credentials_file.resolve())
    os.umask(0o077)
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    logging.disable(logging.CRITICAL)
    from elt_rlvr.task import load_official
    from elt_rlvr.environment import ELTEnvironment
    from elt_rlvr.motherduck_warehouse import MotherDuckWarehouse
    from elt_rlvr.protocol_guard import run_guarded_episode
    import tinker

    with sqlite3.connect((raw / "trains.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        cars = [dict(row) for row in db.execute("SELECT * FROM cars ORDER BY id")]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/trains/cars":
                query = parse_qs(url.query)
                offset, limit = int(query.get("offset", [0])[0]), int(query.get("limit", [1000])[0])
                payload, kind = json.dumps(cars[offset:offset + limit]).encode(), "application/json"
            elif url.path == "/train.csv":
                payload, kind = (raw / "train.csv").read_bytes(), "text/csv"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = "http://127.0.0.1:" + str(server.server_port)
    os.environ["ELT_API_URL"] = endpoint
    core = None
    record = {"started_at": now(), "status": "starting", "requested_model": MODEL,
        "official_task": True, "task": "trains", "destination": "motherduck",
        "diagnostic_after_observed_failure": True, "optimizer_steps": 0,
        "semantic_review": a.semantic_review, "persistent_checkpoints_requested": 0,
        "source_hashes_verified": True, "new_platform_jobs": 0,
        "cloud_cleanup_completed": False}

    def save():
        (out / "service_receipt.json").write_text(json.dumps(record, indent=2) + "\n")

    save()
    try:
        task = load_official(str(a.benchmark_root.resolve()), "trains",
                             str(a.gold_root.resolve()), destination="motherduck")
        sources = {key: {**value, "options": dict(value["options"])}
                   for key, value in task.sources.items()}
        sources["flat_files.train"]["options"]["path"] = endpoint + "/train.csv"
        task = replace(task, sources=sources)
        with tinker.ServiceClient(display_name="elt-official-free-diagnostic") as service:
            client = FreeTinkerClient(service, out, max_tokens=a.max_tokens)
            record.update(status="running", server_model_name=client.info.model_data.model_name,
                          training_model_id=client.info.model_id)
            save()
            core = ELTEnvironment(task, MotherDuckWarehouse, max_steps=a.max_turns, max_seconds=1800)
            options = dict(max_turns=a.max_turns, max_context_bytes=262144,
                provide_source_profiles=True, provide_load_state=True,
                provide_table_catalog=True)
            if a.semantic_review:
                options["semantic_review"] = True
            summary = run_guarded_episode(core, client, out, **options)
            record.update(status="completed", summary=summary,
                native_tool_transport_normalizations=client.native_calls,
                official_task_definition_unchanged=True)
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        raise RuntimeError("Official free rollout failed: " + type(exc).__name__) from None
    finally:
        try:
            if core is not None:
                core.close()
                record["cloud_cleanup_completed"] = True
        finally:
            server.shutdown()
            record["finished_at"] = now()
            save()
    print(json.dumps({"status": record["status"], "reward": summary["reward"],
        "fresh_replay_verified": summary["fresh_replay_verified"],
        "receipt": str(out / "service_receipt.json")}))
    return 0 if summary["fresh_replay_verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
