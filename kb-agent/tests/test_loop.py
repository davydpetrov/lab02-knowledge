"""Цикл агента з базою знань без звернень до LLM: рішення задає сценарій."""
import pytest
from agent.errors import DecisionError
from agent.loop import run_agent
from agent.validator import validate_decision


def scripted(decisions):
    queue = iter(decisions)
    return lambda goal, observations, step, max_steps: next(queue)


def test_validator_rejects_unknown_action():
    with pytest.raises(DecisionError):
        validate_decision({"action": "delete_note", "arguments": {"path": "Shadow DOM.md"}})


def test_search_read_finish(tools):
    decide = scripted([
        {"action": "search_knowledge", "arguments": {"query": "Shadow DOM"}},
        {"action": "read_note", "arguments": {"path": "Архітектура Manifest V3/Shadow DOM.md"}},
        {"action": "finish", "arguments": {"answer": "Shadow DOM ізолює стилі [[Shadow DOM]]."}},
    ])
    state = run_agent("Навіщо Shadow DOM?", tools, decide=decide)
    assert state.stop_reason == "finish" and state.llm_calls == 3
    assert state.observations[0].startswith("<fragment")
    assert state.observations[1].startswith("<note")


def test_rejected_action_becomes_observation(tools):
    decide = scripted([
        {"action": "delete_note", "arguments": {"path": "Архітектура Manifest V3/Shadow DOM.md"}},
        {"action": "finish", "arguments": {"answer": "ok"}},
    ])
    state = run_agent("Тест", tools, decide=decide)
    assert state.observations[0].startswith("ERROR: unknown action")
    assert (tools.vault / "Архітектура Manifest V3" / "Shadow DOM.md").exists()


def test_max_steps(tools):
    endless = lambda *a: {"action": "search_knowledge", "arguments": {"query": "Shadow DOM"}}
    state = run_agent("Цикл", tools, decide=endless, max_steps=3)
    assert state.stop_reason == "max_steps" and state.step == 3
