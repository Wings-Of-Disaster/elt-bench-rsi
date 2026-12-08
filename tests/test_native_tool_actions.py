import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from elt_rlvr.model_actions import decode_model_action


def native(name="inspect", arguments="{}", *, content=""):
    return {"role": "assistant", "content": content,
            "tool_calls": [SimpleNamespace(id="call-1", function=SimpleNamespace(
                name=name, arguments=arguments))]}


def test_native_and_text_actions_preserve_identical_sql_bytes():
    sql = "SELECT 'quoted \\\" value' AS label, 3 > 2 AS flag"
    action = {"tool": "sql", "args": {"statement": sql}}
    assert decode_model_action(native("sql", json.dumps(action["args"]))) == action
    assert decode_model_action({"content": json.dumps(action)}) == action


@pytest.mark.parametrize("message", [
    native(arguments='{"key":1,"key":2}'),
    native(arguments='[1,2]'),
    native(name="shell"),
    native(content='{"tool":"submit","args":{}}'),
    {"content": "", "tool_calls": [*native()["tool_calls"], *native()["tool_calls"]]},
    {"content": '{"tool":"inspect","args":{},"tool":"submit"}'},
    {"content": "", "unparsed_tool_calls": ["unfinished"]},
])
def test_ambiguous_or_invalid_calls_are_rejected(message):
    with pytest.raises(ValueError):
        decode_model_action(message)


def test_real_tml_native_calls_complete_fresh_warehouse_pipeline():
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook import renderers, tokenizer_utils
    from elt_rlvr.tinker_recipe import TinkerELTEnv
    from elt_rlvr.environment import ELTEnvironment
    from elt_rlvr.task import load_fixture
    from elt_rlvr.warehouse import DuckDBWarehouse
    import tempfile

    root = Path(__file__).resolve().parents[1]
    renderer = renderers.get_renderer("tml_v0", tokenizer_utils.get_tokenizer(
        "thinkingmachines/Inkling-2-Mini:peft:65536:free"))
    actions = json.loads((root / "fixtures/orders_actions.json").read_text())
    core = ELTEnvironment(load_fixture(root / "fixtures/orders.json"), DuckDBWarehouse)

    async def run(trace_dir):
        env = TinkerELTEnv(core, renderer, trace_dir)
        for i, action in enumerate(actions):
            message = {"role": "assistant", "content": "", "tool_calls": [
                renderers.ToolCall(id=f"native-{i}", function=renderers.ToolCall.FunctionBody(
                    name=action["tool"], arguments=json.dumps(action["args"])))]}
            prefix = renderer.build_generation_prompt(env.messages).to_ints()
            full, _ = renderer.build_supervised_example(env.messages + [message])
            assert full.to_ints()[:len(prefix)] == prefix
            result = await env.step(full.to_ints()[len(prefix):])
            assert env.messages[-1]["role"] == "tool"
            assert env.messages[-1]["tool_call_id"] == env.messages[-2]["tool_calls"][0].id
            assert core.trace[-1]["action"] == action
        assert result.reward == 1.0 and result.episode_done
        assert core.verified_submission
        assert not any(t["observation"].get("error") for t in core.trace)

    try:
        with tempfile.TemporaryDirectory() as temporary:
            asyncio.run(run(temporary))
    finally:
        core.close()
