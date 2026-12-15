"""Verification suite for PyTrace PyTorch 2.15 model and LangGraph agent."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from agent import diagnose, diagnose_file
from pytrace.dataset import build_datasets
from pytrace.inference import DEFAULT_CHECKPOINT_PATH, TriagePredictor
from pytrace.schema import DOMAINS, ROOT_CAUSES
from pytrace.tokenizer import DualTokenizer


class DataAndTokenizerTests(unittest.TestCase):
    """Checks that need no trained model."""

    def test_disjoint_template_splits(self) -> None:
        train, val, test = build_datasets(seed=42)
        tr_ids = {s.template_id for s in train}
        va_ids = {s.template_id for s in val}
        te_ids = {s.template_id for s in test}
        self.assertTrue(tr_ids.isdisjoint(va_ids))
        self.assertTrue(tr_ids.isdisjoint(te_ids))
        self.assertTrue(va_ids.isdisjoint(te_ids))

    def test_tokenizer_serialization(self) -> None:
        tok = DualTokenizer.fit(["KeyError: 'messages'", "RuntimeError: cpu and mps:0"], min_freq=1)
        reloaded = DualTokenizer.from_dict(tok.to_dict())
        ids1, ngs1, raw1 = tok.encode("KeyError: 'messages'")
        ids2, ngs2, raw2 = reloaded.encode("KeyError: 'messages'")
        self.assertEqual(ids1, ids2)
        self.assertEqual(ngs1, ngs2)
        self.assertEqual(raw1, raw2)


@unittest.skipUnless(
    DEFAULT_CHECKPOINT_PATH.exists(),
    "No trained checkpoint. Run `python -m pytrace.train` first (checkpoints are not committed).",
)
class TrainedModelTests(unittest.TestCase):
    """Checks that run the trained TriageTransformer and the offline agent."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = TriagePredictor(DEFAULT_CHECKPOINT_PATH)

    def test_checkpoint_device_and_outputs(self) -> None:
        res = self.predictor.predict("RuntimeError: Expected all tensors to be on the same device, cpu and mps:0!")
        self.assertIn(res.root_cause, ROOT_CAUSES)
        self.assertIn(res.domain, DOMAINS)
        self.assertGreater(res.root_cause_confidence, 0.3)
        self.assertGreater(len(res.attention_highlights), 0)
        if torch.backends.mps.is_available():
            self.assertEqual(res.device, "mps")

    def test_unseen_realistic_tracebacks(self) -> None:
        cases = [
            (
                "Traceback (most recent call last):\n"
                '  File "run_me.py", line 1, in <module>\n'
                "    from langchain.tools import tool\n"
                "ModuleNotFoundError: No module named 'langchain'",
                "venv_or_import",
            ),
            (
                "model_with_tools = model.bind_tools(tools_by_name)\n"
                "ValueError: Unsupported function\nadd\n"
                "Functions must be passed in as Dict, pydantic.BaseModel, or Callable.",
                "api_or_signature",
            ),
            (
                "for tool_call in state['message'][-1].tool_calls:\nKeyError: 'message'",
                "state_or_schema_key",
            ),
            (
                "TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64.",
                "tensor_shape_or_dtype",
            ),
            (
                "RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cpu and mps:0!",
                "device_or_memory",
            ),
            (
                "RuntimeError: Trying to backward through the graph a second time after loss.backward()",
                "autograd_or_numerical",
            ),
            (
                "json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes in mcp_config.json",
                "file_path_or_config",
            ),
            (
                "langgraph.errors.GraphRecursionError: Recursion limit of 25 reached without hitting a stop condition.",
                "runtime_control_flow",
            ),
        ]
        for text, expected in cases:
            with self.subTest(expected=expected):
                pred = self.predictor.predict(text)
                self.assertEqual(pred.root_cause, expected, f"Got {pred.root_cause} ({pred.top_causes}) for: {text}")

    def test_offline_agent_diagnosis(self) -> None:
        res = diagnose(
            "RuntimeError: mat1 and mat2 shapes cannot be multiplied (16x64 and 32x128) in train.py",
            offline=True,
        )
        self.assertEqual(res["triage"]["root_cause"], "tensor_shape_or_dtype")
        self.assertIn("check_hardware_mps", [p[0] for p in res["triage"]["recommended_probes"]])
        self.assertIn("PyTrace Neural Diagnosis", res["messages"][-1].content)
        self.assertIn("PyTorch:", res["probe_evidence"])

    def test_diagnose_file_execution_capture(self) -> None:
        workspace = Path(__file__).resolve().parent.parent
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            dir=workspace,
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write("state = {'messages': ['hi']}\nprint(state['message'])\n")
            tmp_path = Path(tmp.name)

        try:
            rel_name = tmp_path.name
            res = diagnose_file(rel_name, offline=True, workspace=workspace)
            self.assertEqual(res["triage"]["root_cause"], "state_or_schema_key")
            self.assertIn("KeyError: 'message'", res["raw_input"])
            self.assertIn("PyTrace Neural Diagnosis", res["messages"][-1].content)
        finally:
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
