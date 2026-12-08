"""Offline checks for the dedicated free-tier step runner, never backend training."""
import asyncio
import importlib.util
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("tinker_cookbook")
import tinker
import torch
from tinker_cookbook import renderers, tokenizer_utils

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("free_step_runner", ROOT / "scripts/run_tinker_free_optimizer_step.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Offline tests cannot connect to the network")
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


async def ready(value):
    return value


class FakeTrainingClient:
    def __init__(self, *, mixed_rewards=True, fail_forward=False):
        self.mixed_rewards = mixed_rewards
        self.fail_forward = fail_forward
        self.forward_calls = self.optim_calls = self.sampler_saves = 0
        self.sampling_calls = 0
        tokenizer = tokenizer_utils.get_tokenizer(runner.MODEL)
        self.renderer = renderers.get_renderer(runner.RENDERER, tokenizer)
        self.actions = json.loads((ROOT / "fixtures/orders_actions.json").read_text())

    def get_info(self):
        return SimpleNamespace(model_id="offline-fake-model", model_data=SimpleNamespace(model_name=runner.MODEL))

    def save_weights_and_get_sampling_client(self, *, kind, record_stability_info):
        assert kind == "snapshot" and record_stability_info
        self.sampler_saves += 1
        return ready(self)

    def sample(self, *, prompt, num_samples, sampling_params):
        assert num_samples == 1
        i = self.sampling_calls
        self.sampling_calls += 1
        if not self.mixed_rewards or i == 1:
            action = {"tool": "submit", "args": {}}
        else:
            action = self.actions[0 if i == 0 else i - 1]
        # Real native TML framing, not raw encode(JSON) plus a guessed stop ID.
        messages = [{"role": "user", "content": "offline test"}]
        prefix = self.renderer.build_generation_prompt(messages).to_ints()
        full, _ = self.renderer.build_supervised_example(messages + [
            {"role": "assistant", "content": json.dumps(action)}])
        assert full.to_ints()[:len(prefix)] == prefix
        tokens = full.to_ints()[len(prefix):]
        sequence = tinker.SampledSequence(stop_reason="stop", sequence_id=f"offline-fake-{i}",
            _tokens_list=tokens, _logprobs_list=[-1.0] * len(tokens))
        return ready(tinker.SampleResponse(sequences=[sequence]))

    def forward_backward(self, data, **kwargs):
        self.forward_calls += 1
        assert kwargs["loss_fn"] == "stable_reinforce"
        assert all(d.loss_fn_input_spans is not None for d in data)
        if self.fail_forward:
            async def fail():
                raise RuntimeError("offline failure, not a remote request")
            return fail()
        outputs = [{"logprobs": tinker.TensorData.from_torch(
            torch.full((len(d.loss_fn_inputs["target_tokens"].data),), -1.0))} for d in data]
        return ready(tinker.ForwardBackwardOutput(loss_fn_output_type="stable_reinforce",
                                                  loss_fn_outputs=outputs))

    def optim_step(self, params):
        self.optim_calls += 1
        return ready(tinker.OptimStepResponse(metrics={"offline_mock/ack": 1.0}))


class FakeService:
    def __init__(self, client):
        self.client = client

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def create_lora_training_client(self, model, *, rank):
        assert model == runner.MODEL and model.endswith(":free") and rank == 16
        return ready(self.client)


def setup_run(tmp_path, monkeypatch, **kwargs):
    client = FakeTrainingClient(**kwargs)
    monkeypatch.setattr(tinker, "ServiceClient", lambda **kw: FakeService(client))
    args = runner.parser().parse_args(["--group-size", "2"])
    evidence = runner.Evidence(tmp_path, mode="offline_unit_test")
    return args, evidence, client


def test_dry_run_does_not_read_key_file(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["runner", "--key-file", "/nonexistent/private-key"])
    assert runner.main() == 0
    assert json.loads(capsys.readouterr().out)["network_calls"] == 0


def test_fixed_model_cannot_be_overridden_by_cli():
    with pytest.raises(SystemExit):
        runner.parser().parse_args(["--model", "a-paid-model"])


def test_real_renderer_execution_reward_and_cookbook_step_with_fake_service(tmp_path, monkeypatch):
    args, evidence, client = setup_run(tmp_path, monkeypatch)
    result = asyncio.run(runner.run(args, evidence))
    assert sorted(result["execution_rewards"]) == [0.0, 1.0]
    assert result["training_data"]["nonzero_advantage_tokens"] > 0
    assert all(row["provenance_spans"] > 0 for row in result["training_data"]["datums"])
    assert client.forward_calls == client.optim_calls == client.sampler_saves == 1
    assert result["optimizer_acknowledgements"] == 1
    assert evidence.count("forward_backward_acknowledged") == 1
    assert result["persistent_checkpoints_requested"] == 0
    # Offline fakes can verify plumbing, never claim an actual backend step.
    assert result["actual_optimizer_steps"] == 0 and not result["accepted"]
    assert sorted(json.loads((tmp_path / "rollouts_0.json").read_text())["advantages"]) == [-0.5, 0.5]


def test_uniform_execution_rewards_never_call_optimizer(tmp_path, monkeypatch):
    args, evidence, client = setup_run(tmp_path, monkeypatch, mixed_rewards=False)
    result = asyncio.run(runner.run(args, evidence))
    assert result["execution_rewards"] == [0.0, 0.0]
    assert result["status"] == "zero_advantage_not_accepted"
    assert client.forward_calls == client.optim_calls == 0
    assert not result["accepted"]


def test_queued_optimizer_future_is_collected_after_forward_failure(tmp_path, monkeypatch):
    args, evidence, client = setup_run(tmp_path, monkeypatch, fail_forward=True)
    with pytest.raises(RuntimeError, match="offline failure"):
        asyncio.run(runner.run(args, evidence))
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["status"] == "failed_or_uncertain" and not receipt["accepted"]
    assert evidence.count("optim_step_acknowledged") == 1
    assert client.optim_calls == 1  # Never automatically retry a possibly executed step.


def test_optimizer_cap_is_enforced_before_a_second_request(tmp_path):
    async def check():
        evidence = runner.Evidence(tmp_path, mode="offline_unit_test")
        raw = SimpleNamespace(optim_step=lambda params: ready(tinker.OptimStepResponse()))
        wrapped = runner.RecordedTrainingClient(raw, evidence)
        await wrapped.optim_step(tinker.AdamParams(learning_rate=1e-5))
        with pytest.raises(RuntimeError, match="Only one"):
            wrapped.optim_step(tinker.AdamParams(learning_rate=1e-5))
        assert evidence.count("optim_step_submitted") == 1
    asyncio.run(check())


def test_unexpected_optimizer_response_is_not_an_ack(tmp_path):
    async def check():
        evidence = runner.Evidence(tmp_path, mode="offline_unit_test")
        future = runner.RecordedFuture(ready({"accepted": True}), "optim_step", evidence,
                                       tinker.OptimStepResponse)
        with pytest.raises(TypeError, match="response type"):
            await future
        assert evidence.count("optim_step_acknowledged") == 0
        assert evidence.count("optim_step_failed") == 1
    asyncio.run(check())


def test_server_exception_text_is_never_written_to_event_receipt(tmp_path):
    async def check():
        evidence = runner.Evidence(tmp_path, mode="offline_unit_test")
        async def failure():
            raise RuntimeError("private-credential-must-not-be-logged")
        future = runner.RecordedFuture(failure(), "optim_step", evidence, tinker.OptimStepResponse)
        with pytest.raises(RuntimeError):
            await future
        log = (tmp_path / "api_events.jsonl").read_text()
        assert "private-credential" not in log
        assert '"error_type": "RuntimeError"' in log
    asyncio.run(check())
