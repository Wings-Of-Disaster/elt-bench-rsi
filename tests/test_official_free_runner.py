"""Guard the free-only runner and its native TML action transport."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("tinker_cookbook")
from tinker_cookbook import renderers, tokenizer_utils

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("official_free_runner",
    ROOT / "scripts/run_official_trains_tinker_free.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class Future:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


def test_paid_model_override_is_unavailable():
    with pytest.raises(SystemExit):
        runner.parser().parse_args(["--model", "a-paid-model"])


def test_server_model_mismatch_stops_before_snapshot(tmp_path):
    class Client:
        def get_info(self):
            return SimpleNamespace(model_data=SimpleNamespace(model_name="paid-model"))

        def save_weights_and_get_sampling_client(self, **kwargs):
            raise AssertionError("Unexpected sampling snapshot")

    class Service:
        def create_lora_training_client(self, model, rank):
            assert model == runner.MODEL and model.endswith(":free")
            return Future(Client())

    with pytest.raises(RuntimeError, match="fixed free model"):
        runner.FreeTinkerClient(Service(), tmp_path)


def test_real_renderer_native_call_is_converted_without_sql_changes(tmp_path):
    renderer = renderers.get_renderer("tml_v0", tokenizer_utils.get_tokenizer(runner.MODEL))
    messages = [{"role": "user", "content": "Inspect the source schema."}]
    action = {"tool": "sql", "args": {"statement": "SELECT COUNT(*) AS n FROM source"}}
    message = {"role": "assistant", "content": "", "tool_calls": [
        renderers.ToolCall(id="query", function=renderers.ToolCall.FunctionBody(
            name="sql", arguments=json.dumps(action["args"])))]}
    prefix = renderer.build_generation_prompt(messages).to_ints()
    full, _ = renderer.build_supervised_example(messages + [message])
    tokens = full.to_ints()[len(prefix):]

    class Sampler:
        def sample(self, prompt, num_samples, sampling_params):
            assert num_samples == 1
            return Future(SimpleNamespace(sequences=[SimpleNamespace(tokens=tokens,
                logprobs=[-1.0] * len(tokens), sequence_id="offline-native", stop_reason="stop")]))

    client = runner.FreeTinkerClient.__new__(runner.FreeTinkerClient)
    client.output, client.renderer, client.sampler = tmp_path, renderer, Sampler()
    client.calls = client.native_calls = 0
    client.max_tokens, client.seed = 2048, 127
    output, stop = client.complete(messages)
    assert stop == "stop" and json.loads(output) == action
    assert client.native_calls == 1
    record = json.loads((tmp_path / "raw_generations.jsonl").read_text())
    assert record["native_tool_call"] and record["tokens"] == tokens
