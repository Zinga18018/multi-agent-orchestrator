"""Execute the shipped scripts without Streamlit, model weights, or a server."""

import importlib
import runpy
import sys
import unittest
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class FakeRole(str, Enum):
    PLANNER = "planner"
    CODER = "coder"
    RESEARCHER = "researcher"
    ANALYST = "analyst"
    SYNTHESIZER = "synthesizer"


class FakePool:
    def __init__(self, config):
        self.config = config
        self.calls = []
        self.load = Mock()

    def run(self, role, prompt, max_tokens):
        self.calls.append((role.value, prompt, max_tokens))
        return SimpleNamespace(role=role.value, output=f"{role.value} result", inference_ms=1.0)


def fake_core_modules():
    core = ModuleType("core")
    core.__path__ = [str(ROOT / "core")]
    agents = ModuleType("core.agents")
    agents.AgentPool = FakePool
    agents.Role = FakeRole
    agents.AgentOutput = SimpleNamespace
    return {"core": core, "core.agents": agents}


def load_core(core):
    core.AgentPool = FakePool
    core.Orchestrator = importlib.import_module("core.orchestrator").Orchestrator
    core.OrchestratorConfig = importlib.import_module("core.config").OrchestratorConfig


class TestEntrypoints(unittest.TestCase):
    def run_ui(self, task, specialists):
        st = Mock(
            cache_resource=lambda fn: fn,
            text_area=Mock(return_value=task),
            multiselect=Mock(return_value=specialists),
            slider=Mock(return_value=180),
            button=Mock(return_value=True),
            spinner=Mock(side_effect=lambda *args, **kwargs: nullcontext()),
            expander=Mock(side_effect=lambda *args, **kwargs: nullcontext()),
        )
        modules = {**fake_core_modules(), "streamlit": st}
        with patch.dict(sys.modules, modules):
            load_core(modules["core"])
            result = runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        return st, result["pool"]

    def test_run_pipeline_uses_selected_specialists_and_renders_results(self):
        st, pool = self.run_ui("Analyze a sample.", ["analyst", "coder"])
        pool.load.assert_called_once()
        self.assertEqual([r for r, _, _ in pool.calls], ["planner", "analyst", "coder", "synthesizer"])
        self.assertTrue(all(tokens == 180 for _, _, tokens in pool.calls))
        self.assertIn("planner result", pool.calls[1][1])
        self.assertIn("analyst result", pool.calls[-1][1])
        self.assertEqual(
            [c.args[0] for c in st.markdown.call_args_list],
            ["planner result", "analyst result", "coder result", "synthesizer result"],
        )

    def test_empty_selection_keeps_planning_and_synthesis(self):
        _, pool = self.run_ui("Summarize a task.", [])
        self.assertEqual([r for r, _, _ in pool.calls], ["planner", "synthesizer"])

    def test_blank_task_does_not_invoke_pipeline(self):
        st, pool = self.run_ui("  ", ["coder"])
        self.assertEqual(pool.calls, [])
        st.markdown.assert_not_called()

    def test_direct_api_launcher_defaults_to_loopback_without_reload(self):
        uvicorn = SimpleNamespace(run=Mock())
        modules = {
            **fake_core_modules(),
            "fastapi": SimpleNamespace(FastAPI=Mock()),
            "fastapi.middleware": ModuleType("fastapi.middleware"),
            "fastapi.middleware.cors": SimpleNamespace(CORSMiddleware=Mock()),
            "api": SimpleNamespace(register_routes=Mock()),
            "uvicorn": uvicorn,
        }
        with patch.dict(sys.modules, modules):
            load_core(modules["core"])
            runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
        uvicorn.run.assert_called_once_with("main:app", host="127.0.0.1", port=8005)


if __name__ == "__main__":
    unittest.main()
