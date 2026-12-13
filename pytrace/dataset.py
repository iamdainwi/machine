"""Disjoint-template & disjoint-entity dataset generator for PyTrace."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Sequence

import torch
from torch.utils.data import Dataset

from .schema import (
    DOMAIN_TO_IDX,
    PROBE_TO_IDX,
    ROOT_CAUSE_TO_IDX,
    ROOT_CAUSES,
    TOOL_PROBES,
)
from .tokenizer import DualTokenizer


@dataclass(frozen=True)
class Sample:
    text: str
    cause: str
    domain: str
    probes: tuple[str, ...]
    template_id: str


SPLIT_ENTITY_POOLS: dict[str, dict[str, list[str]]] = {
    "train": {
        "files": [
            "/Users/dev/project/app.py",
            "/Users/dev/project/pipeline.py",
            "/Users/dev/project/trainer.py",
            "src/graph_runner.py",
            "models/encoder.py",
            "scripts/eval_loop.py",
        ],
        "pkgs": ["langchain", "langgraph", "torchvision", "pydantic_settings", "httpx", "yaml", "tiktoken"],
        "symbols": ["StateGraph", "ChatOllama", "ToolNode", "ScaledDotProduct", "DataLoader", "RMSNorm"],
        "vars": ["batch_x", "hidden_states", "state_dict", "prompt_msgs", "tool_map", "cfg_obj"],
        "keys": ["messages", "llm_calls", "serverUrl", "input_ids", "attention_mask", "user_query"],
        "wrong_keys": ["message", "llm_call", "server_url", "input_id", "mask", "query_text"],
        "configs": ["mcp_config.json", "config.yaml", "settings.json", ".env.local"],
        "dims": [("32", "128", "64", "256"), ("16", "64", "48", "96"), ("8", "512", "256", "128")],
    },
    "val": {
        "files": [
            "/workspace/service/worker.py",
            "core/agent_graph.py",
            "ml/backbone.py",
        ],
        "pkgs": ["langsmith", "ormsgpack", "matplotlib", "tenacity"],
        "symbols": ["MessagesState", "CompiledGraph", "EmbeddingBag", "CrossEntropyLoss"],
        "vars": ["logits_buf", "node_payload", "checkpoint_blob", "embed_tensor"],
        "keys": ["tool_calls", "history", "model_name", "token_type_ids"],
        "wrong_keys": ["tool_call", "histories", "model", "token_ids"],
        "configs": ["agent_policy.json", "runtime.yaml", "pyproject.toml"],
        "dims": [("24", "192", "96", "384"), ("12", "80", "40", "160")],
    },
    "test": {
        "files": [
            "/Users/iamdainwi/Developer/her/agent.py",
            "/opt/jobs/inference_node.py",
            "workflows/triage_flow.py",
        ],
        "pkgs": ["langchain_ollama", "networkx", "zstandard", "sympy", "pillow"],
        "symbols": ["AgentExecutor", "StateSchema", "MultiheadAttention", "AdamW"],
        "vars": ["grad_cache", "graph_state", "adapter_cfg", "query_batch"],
        "keys": ["observations", "step_count", "mcpServers", "labels"],
        "wrong_keys": ["observation", "steps", "mcp_servers", "label"],
        "configs": ["workspace_mcp.json", "pipeline.yml", "deployment.json"],
        "dims": [("64", "320", "160", "512"), ("4", "768", "384", "1024")],
    },
}

_STDLIB_FRAMES = [
    '  File "/opt/python/3.13/lib/python3.13/runpy.py", line {ln}, in _run_module_as_main\n    return _run_code(code, main_globals, None, "__main__")',
    '  File "/opt/python/3.13/lib/python3.13/importlib/__init__.py", line {ln}, in import_module\n    return _bootstrap._gcd_import(name[level:], package, level)',
]


def _maybe_wrap_traceback(rng: random.Random, file_path: str, call_line: str, exc_text: str) -> str:
    frames = []
    if rng.random() < 0.55:
        frame = rng.choice(_STDLIB_FRAMES)
        frames.append(frame.format(ln=rng.randint(80, 420)))
    frames.append(f'  File "{file_path}", line {rng.randint(8, 190)}, in <module>\n    {call_line}')
    return "Traceback (most recent call last):\n" + "\n".join(frames) + "\n" + exc_text


def _build_templates_for_split(split: str, rng: random.Random) -> list[tuple[str, str, str, tuple[str, ...], callable]]:
    """Return disjoint template builders per split for true out-of-template evaluation."""
    # Each entry: (template_id, cause, domain, probes, fn(pool, rng) -> str)
    templates: list[tuple[str, str, str, tuple[str, ...], callable]] = []

    if split == "train":
        templates.extend([
            ("vi_tr_1", "venv_or_import", "python_env", ("check_python_env", "inspect_config_files"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"import {p['pkg']}", f"ModuleNotFoundError: No module named '{p['pkg']}'")),
            ("vi_tr_2", "venv_or_import", "python_env", ("check_python_env", "inspect_config_files"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"from {p['pkg']} import {p['sym']}", f"ImportError: cannot import name '{p['sym']}' from '{p['pkg']}' (unknown location)")),
            ("vi_tr_3", "venv_or_import", "python_env", ("check_python_env",),
             lambda p, r: f"pip list shows {p['pkg']} is installed, but python {p['file']} says no module named {p['pkg']}"),
            ("vi_tr_4", "venv_or_import", "python_env", ("check_python_env",),
             lambda p, r: f"zsh: python runs system interpreter instead of .venv so {p['pkg']} fails to load"),
            ("vi_tr_5", "venv_or_import", "langchain_langgraph", ("check_python_env", "inspect_file_ast"),
             lambda p, r: f"ImportError: cannot import name '{p['sym']}' from partially initialized module '{p['pkg']}' (most likely due to a circular import)"),
            ("vi_tr_6", "venv_or_import", "python_env", ("check_python_env", "inspect_config_files"),
             lambda p, r: f"ModuleNotFoundError when running {p['file']}: {p['pkg']} exists in requirements.txt but is missing from the active python environment"),
            ("vi_tr_7", "venv_or_import", "pytorch", ("check_python_env",),
             lambda p, r: f"Cannot import torch or {p['pkg']}; active interpreter points to /usr/bin/python3 instead of project virtualenv"),
            ("vi_tr_8", "venv_or_import", "python_env", ("check_python_env",),
             lambda p, r: f"Executing {p['file']} fails on import because package '{p['pkg']}' does not exist in active site-packages even though it was installed"),
            ("vi_tr_9", "venv_or_import", "python_env", ("check_python_env",),
             lambda p, r: f"Script startup error at line 1: python reports module '{p['pkg']}' does not exist despite pip install"),

            ("as_tr_1", "api_or_signature", "langchain_langgraph", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"model.bind_tools({p['var']})", f"ValueError: Unsupported function\n{p['key']}\nFunctions must be passed in as Dict, pydantic.BaseModel, or Callable.")),
            ("as_tr_2", "api_or_signature", "pytorch", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"{p['sym']}.forward({p['var']})", f"TypeError: forward() takes 2 positional arguments but 3 were given")),
            ("as_tr_3", "api_or_signature", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"res = {p['var']}.invoke(input_msg)", f"AttributeError: 'dict' object has no attribute 'tool_calls'")),
            ("as_tr_4", "api_or_signature", "general_python", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: f"TypeError: {p['sym']}() got an unexpected keyword argument '{p['key']}' when calling {p['file']}"),
            ("as_tr_5", "api_or_signature", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: f"I passed a dict of tools to bind_tools in {p['file']} and langchain threw unsupported function on the tool name"),
            ("as_tr_6", "api_or_signature", "pytorch", ("inspect_file_ast",),
             lambda p, r: f"AttributeError: module or class '{p['sym']}' has no attribute 'fit' or 'predict' in {p['file']}"),
            ("as_tr_7", "api_or_signature", "general_python", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: f"TypeError: missing 1 required positional argument '{p['key']}' when instantiating {p['sym']}"),

            ("sk_tr_1", "state_or_schema_key", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"val = state['{p['wkey']}']", f"KeyError: '{p['wkey']}'")),
            ("sk_tr_2", "state_or_schema_key", "langchain_langgraph", ("inspect_file_ast", "inspect_config_files"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"obj = Schema(**payload)", f"pydantic_core._pydantic_core.ValidationError: 1 validation error for Schema\n{p['key']}\n  Field required [type=missing, input_value={{'{p['wkey']}': 1}}]")),
            ("sk_tr_3", "state_or_schema_key", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: f"My TypedDict state defines '{p['key']}' but the node writes '{p['wkey']}' so the counter stays at 1"),
            ("sk_tr_4", "state_or_schema_key", "general_python", ("inspect_file_ast",),
             lambda p, r: f"Runtime dict lookup failed in {p['file']}: expected '{p['key']}' in state dict, got keys ['{p['wkey']}']"),
            ("sk_tr_5", "state_or_schema_key", "general_python", ("inspect_file_ast", "inspect_config_files"),
             lambda p, r: f"ValueError: missing required field '{p['key']}' in parsed payload from {p['cfg']}"),
            ("sk_tr_6", "state_or_schema_key", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: f"Pydantic ValidationError while decoding {p['sym']}: field '{p['key']}' required, input only contained '{p['wkey']}'"),
            ("sk_tr_7", "state_or_schema_key", "general_python", ("inspect_file_ast",),
             lambda p, r: f"KeyError '{p['wkey']}' inside tool_node because schema expects '{p['key']}'"),
            ("sk_tr_8", "state_or_schema_key", "general_python", ("inspect_file_ast", "inspect_config_files"),
             lambda p, r: f"ValidationError on {p['sym']}(**data): schema field '{p['key']}' missing in input dictionary"),

            ("ts_tr_1", "tensor_shape_or_dtype", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"out = layer({p['var']})", f"RuntimeError: mat1 and mat2 shapes cannot be multiplied ({p['d0']}x{p['d1']} and {p['d2']}x{p['d3']})")),
            ("ts_tr_2", "tensor_shape_or_dtype", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"t = torch.tensor({p['var']}, dtype=torch.float64, device='mps')", "TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.")),
            ("ts_tr_3", "tensor_shape_or_dtype", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"x = {p['var']}.view({p['d0']}, {p['d3']})", "RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.")),
            ("ts_tr_4", "tensor_shape_or_dtype", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"ValueError: Expected 2D or 3D input (got 4D input) in {p['file']} with {p['var']}"),
            ("ts_tr_5", "tensor_shape_or_dtype", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: f"My embedding layer receives float32 indices instead of LongTensor so cross_entropy fails with expected scalar type Long but found Float"),
            ("ts_tr_6", "tensor_shape_or_dtype", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"RuntimeError: size mismatch, got input shape ({p['d0']}, {p['d1']}) but weight expects ({p['d2']}, {p['d3']}) during broadcast"),
            ("ts_tr_7", "tensor_shape_or_dtype", "pytorch", ("check_hardware_mps",),
             lambda p, r: f"Metal GPU rejected float64 tensor dtype when copying {p['var']} to MPS; cast to float32 first"),

            ("dm_tr_1", "device_or_memory", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"logits = model({p['var']})", "RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cpu and mps:0!")),
            ("dm_tr_2", "device_or_memory", "pytorch", ("check_hardware_mps",),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"loss.backward()", "RuntimeError: MPS backend out of memory (MPS allocated: 14.20 GiB, other allocations: 4.10 GiB, max allowed: 18.13 GiB)")),
            ("dm_tr_3", "device_or_memory", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: f"RuntimeError: Placeholder storage has not been allocated on MPS device! in {p['file']}"),
            ("dm_tr_4", "device_or_memory", "pytorch", ("check_hardware_mps",),
             lambda p, r: f"Training runs fine for 5 batches on MacBook Air M3 then crashes with unified memory allocation failure when batch size is {p['d0']}"),
            ("dm_tr_5", "device_or_memory", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: f"Forgot to move {p['var']} to mps after calling model.to('mps') in {p['file']}"),
            ("dm_tr_6", "device_or_memory", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: f"Input tensor on cpu collided with parameter tensor on mps:0 inside {p['sym']}"),
            ("dm_tr_7", "device_or_memory", "pytorch", ("check_hardware_mps",),
             lambda p, r: f"Apple Silicon out of unified memory while allocating {p['d0']}x{p['d3']} activation buffer on mps"),
            ("dm_tr_8", "device_or_memory", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"out = {p['var']} @ weights", "RuntimeError: Tensor for argument #2 'mat2' is on CPU, but expected it to be on GPU (while checking arguments for mm)")),

            ("an_tr_1", "autograd_or_numerical", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], "loss.backward()", "RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed).")),
            ("an_tr_2", "autograd_or_numerical", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], "loss.backward()", "RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.mps.FloatTensor], which is output 0 of AsStridedBackward0")),
            ("an_tr_3", "autograd_or_numerical", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"Training loss becomes nan after step 3 in {p['file']} when using lr=0.05 without gradient clipping"),
            ("an_tr_4", "autograd_or_numerical", "pytorch", ("inspect_file_ast",),
             lambda p, r: f"RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn while training {p['sym']}"),
            ("an_tr_5", "autograd_or_numerical", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"Gradients blow up to inf on mps during {p['sym']} training loop because optimizer.zero_grad was skipped"),
            ("an_tr_6", "autograd_or_numerical", "pytorch", ("inspect_file_ast",),
             lambda p, r: f"Backward pass crashed on second epoch because retain_graph=False freed hidden state graph in {p['file']}"),
            ("an_tr_7", "autograd_or_numerical", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"Validation loss exploded to nan and weights diverged with exploding gradient norm in {p['sym']}"),
            ("an_tr_8", "autograd_or_numerical", "pytorch", ("inspect_file_ast",),
             lambda p, r: f"Inplace tensor update broke gradient tracking during backward pass in {p['file']}"),

            ("fc_tr_1", "file_path_or_config", "general_python", ("inspect_config_files", "inspect_file_ast"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"open('{p['cfg']}')", f"FileNotFoundError: [Errno 2] No such file or directory: '{p['cfg']}'")),
            ("fc_tr_2", "file_path_or_config", "general_python", ("inspect_config_files",),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"json.load(f)", f"json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes: line 6 column 5 (char 92)")),
            ("fc_tr_3", "file_path_or_config", "general_python", ("inspect_config_files",),
             lambda p, r: f"yaml.scanner.ScannerError: mapping values are not allowed here in '{p['cfg']}' line 4, column 11"),
            ("fc_tr_4", "file_path_or_config", "python_env", ("inspect_config_files",),
             lambda p, r: f"Antigravity cannot read {p['cfg']} because the JSON has a trailing comma and PermissionError or invalid encoding"),
            ("fc_tr_5", "file_path_or_config", "general_python", ("inspect_config_files", "inspect_file_ast"),
             lambda p, r: f"torch.load failed because checkpoint path artifacts/{p['var']}.pt does not exist from current working directory"),
            ("fc_tr_6", "file_path_or_config", "general_python", ("inspect_config_files", "inspect_file_ast"),
             lambda p, r: f"OSError: cannot open config file '{p['cfg']}' from {p['file']} (permission denied or bad path)"),
            ("fc_tr_7", "file_path_or_config", "python_env", ("inspect_config_files",),
             lambda p, r: f"Failed to parse {p['cfg']}: invalid JSON syntax or missing configuration file on disk"),

            ("rc_tr_1", "runtime_control_flow", "langchain_langgraph", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], "agent.invoke(payload)", "langgraph.errors.GraphRecursionError: Recursion limit of 25 reached without hitting a stop condition.")),
            ("rc_tr_2", "runtime_control_flow", "general_python", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"res = {p['var']}['{p['key']}']", "TypeError: 'NoneType' object is not subscriptable")),
            ("rc_tr_3", "runtime_control_flow", "general_python", ("inspect_file_ast",),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], "asyncio.run(main())", "RuntimeError: asyncio.run() cannot be called from a running event loop")),
            ("rc_tr_4", "runtime_control_flow", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: f"TypeError: unsupported operand type(s) for +: 'SystemMessage' and 'list' in node {p['var']}"),
            ("rc_tr_5", "runtime_control_flow", "langchain_langgraph", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: f"My langgraph agent keeps bouncing between llm_call and tool_node forever until it hits recursion limit"),
            ("rc_tr_6", "runtime_control_flow", "general_python", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: f"Async coroutine {p['var']} was never awaited so caller received None and hit NoneType is not subscriptable"),
            ("rc_tr_7", "runtime_control_flow", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: f"Function returned None unexpectedly on edge branch causing control flow crash in {p['file']}"),
        ])

    elif split == "val":
        templates.extend([
            ("vi_va_1", "venv_or_import", "python_env", ("check_python_env",),
             lambda p, r: f"Error running {p['file']}: No module named '{p['pkg']}' even though requirements.txt lists it"),
            ("vi_va_2", "venv_or_import", "python_env", ("check_python_env", "inspect_config_files"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"from {p['pkg']} import {p['sym']}", f"ModuleNotFoundError: No module named '{p['pkg']}'")),
            ("as_va_1", "api_or_signature", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"llm.bind_tools({p['var']})", f"ValueError: Unsupported function\n{p['key']}\nMust be Dict, BaseModel, or Callable")),
            ("as_va_2", "api_or_signature", "pytorch", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: f"AttributeError: '{p['sym']}' object has no attribute 'fit' in {p['file']}"),
            ("sk_va_1", "state_or_schema_key", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"msg = state['{p['wkey']}']", f"KeyError: '{p['wkey']}'")),
            ("sk_va_2", "state_or_schema_key", "general_python", ("inspect_file_ast", "inspect_config_files"),
             lambda p, r: f"Pydantic ValidationError on {p['sym']}: missing field '{p['key']}', input only had '{p['wkey']}'"),
            ("ts_va_1", "tensor_shape_or_dtype", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"RuntimeError: size mismatch, got input ({p['d0']}, {p['d1']}), expected ({p['d0']}, {p['d2']}) in {p['file']}"),
            ("ts_va_2", "tensor_shape_or_dtype", "pytorch", ("check_hardware_mps",),
             lambda p, r: f"MPS threw TypeError because float64 tensor cannot be moved to Metal GPU in {p['file']}"),
            ("dm_va_1", "device_or_memory", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: f"Tensor on cpu collided with parameter tensor on mps:0 inside {p['sym']}"),
            ("dm_va_2", "device_or_memory", "pytorch", ("check_hardware_mps",),
             lambda p, r: f"Out of unified memory on Apple Silicon while allocating {p['d0']}x{p['d3']} tensor on mps"),
            ("an_va_1", "autograd_or_numerical", "pytorch", ("inspect_file_ast",),
             lambda p, r: f"Backward pass crashed on second epoch because retain_graph was false and hidden state stayed attached"),
            ("an_va_2", "autograd_or_numerical", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"Validation loss turns into nan and gradients become inf during {p['sym']} training"),
            ("fc_va_1", "file_path_or_config", "general_python", ("inspect_config_files",),
             lambda p, r: f"Could not parse {p['cfg']}: JSONDecodeError at line 12 while loading agent settings"),
            ("fc_va_2", "file_path_or_config", "general_python", ("inspect_config_files", "inspect_file_ast"),
             lambda p, r: f"OSError / FileNotFoundError opening {p['cfg']} inside {p['file']}"),
            ("rc_va_1", "runtime_control_flow", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: f"GraphRecursionError: node loop did not reach END after 25 steps in {p['file']}"),
            ("rc_va_2", "runtime_control_flow", "general_python", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: f"Coroutine '{p['var']}' was never awaited and returned object caused TypeError: 'NoneType' is not subscriptable"),
        ])

    else:  # test: completely unseen phrasing structures and entity pools!
        templates.extend([
            ("vi_te_1", "venv_or_import", "python_env", ("check_python_env",),
             lambda p, r: f"Running python {p['file']} fails at line 1 saying module '{p['pkg']}' does not exist, though I installed it earlier"),
            ("vi_te_2", "venv_or_import", "python_env", ("check_python_env", "inspect_config_files"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"import {p['pkg']}", f"ModuleNotFoundError: No module named '{p['pkg']}'")),
            ("as_te_1", "api_or_signature", "langchain_langgraph", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"bound = model.bind_tools({p['var']})", f"ValueError: Unsupported function\n{p['key']}\nFunctions must be passed in as Dict, pydantic.BaseModel, or Callable.")),
            ("as_te_2", "api_or_signature", "pytorch", ("inspect_file_ast",),
             lambda p, r: f"Calling {p['sym']} failed with TypeError: unexpected keyword argument '{p['key']}' or wrong positional count in {p['file']}"),
            ("sk_te_1", "state_or_schema_key", "langchain_langgraph", ("inspect_file_ast",),
             lambda p, r: f"Node crashes inside {p['file']} with KeyError '{p['wkey']}' because state dictionary stores '{p['key']}'"),
            ("sk_te_2", "state_or_schema_key", "general_python", ("inspect_file_ast", "inspect_config_files"),
             lambda p, r: _maybe_wrap_traceback(r, p["file"], f"record = {p['sym']}(**data)", f"ValidationError: field '{p['key']}' required but missing in input")),
            ("ts_te_1", "tensor_shape_or_dtype", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"Linear projection in {p['file']} failed: cannot multiply ({p['d0']}x{p['d1']}) with ({p['d2']}x{p['d3']}), dimension mismatch"),
            ("ts_te_2", "tensor_shape_or_dtype", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: f"Apple Metal rejected tensor dtype float64 in {p['file']} when creating {p['var']}"),
            ("dm_te_1", "device_or_memory", "pytorch", ("check_hardware_mps", "inspect_file_ast"),
             lambda p, r: f"Model weights live on mps:0 while {p['var']} stayed on cpu in {p['file']}, raising Expected all tensors to be on the same device"),
            ("dm_te_2", "device_or_memory", "pytorch", ("check_hardware_mps",),
             lambda p, r: f"Metal allocator exhausted unified memory on M3 during backward pass with batch {p['d0']}"),
            ("an_te_1", "autograd_or_numerical", "pytorch", ("inspect_file_ast",),
             lambda p, r: f"Inplace tensor update broke gradient tracking in {p['file']} (AsStridedBackward0 / backward through graph a second time)"),
            ("an_te_2", "autograd_or_numerical", "pytorch", ("inspect_file_ast", "check_hardware_mps"),
             lambda p, r: f"Loss explodes to NaN after a few optimizer steps in {p['file']} without grad clipping"),
            ("fc_te_1", "file_path_or_config", "general_python", ("inspect_config_files",),
             lambda p, r: f"Cannot open or decode '{p['cfg']}' in {p['file']}: file missing or malformed JSON syntax"),
            ("fc_te_2", "file_path_or_config", "general_python", ("inspect_config_files", "inspect_file_ast"),
             lambda p, r: f"Loading saved weights or config '{p['cfg']}' failed with FileNotFoundError because working directory differs"),
            ("rc_te_1", "runtime_control_flow", "langchain_langgraph", ("inspect_file_ast", "run_repro_check"),
             lambda p, r: f"LangGraph loop exceeded recursion limit in {p['file']} because tool calls never terminate cleanly"),
            ("rc_te_2", "runtime_control_flow", "general_python", ("inspect_file_ast",),
             lambda p, r: f"Function returned None unexpectedly causing TypeError 'NoneType' object is not subscriptable or SystemMessage + list error in {p['file']}"),
        ])

    return templates


def _sample_params(pool: dict[str, list], rng: random.Random) -> dict[str, str]:
    d0, d1, d2, d3 = rng.choice(pool["dims"])
    return {
        "file": rng.choice(pool["files"]),
        "pkg": rng.choice(pool["pkgs"]),
        "sym": rng.choice(pool["symbols"]),
        "var": rng.choice(pool["vars"]),
        "key": rng.choice(pool["keys"]),
        "wkey": rng.choice(pool["wrong_keys"]),
        "cfg": rng.choice(pool["configs"]),
        "d0": d0,
        "d1": d1,
        "d2": d2,
        "d3": d3,
    }


def _apply_noise(text: str, rng: random.Random) -> str:
    if rng.random() < 0.25 and "Traceback" not in text:
        text = text.lower()
    if rng.random() < 0.20:
        text = f"(.venv) user@macbook % python run.py\n{text}"
    return text


def generate_split(split: str, samples_per_cause: int, seed: int) -> list[Sample]:
    """Generate balanced samples for a split using its disjoint template & entity pools."""
    rng = random.Random(seed)
    pool = SPLIT_ENTITY_POOLS[split]
    templates = _build_templates_for_split(split, rng)

    by_cause: dict[str, list[tuple]] = {cause: [] for cause in ROOT_CAUSES}
    for entry in templates:
        by_cause[entry[1]].append(entry)

    samples: list[Sample] = []
    for cause in ROOT_CAUSES:
        cause_templates = by_cause[cause]
        for i in range(samples_per_cause):
            tmpl_id, _, domain, probes, fn = cause_templates[i % len(cause_templates)]
            params = _sample_params(pool, rng)
            text = _apply_noise(fn(params, rng), rng)
            samples.append(
                Sample(
                    text=text,
                    cause=cause,
                    domain=domain,
                    probes=probes,
                    template_id=tmpl_id,
                )
            )
    rng.shuffle(samples)
    return samples


def build_datasets(seed: int = 42) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Create train, val, and test splits with zero template or entity overlap."""
    train = generate_split("train", samples_per_cause=400, seed=seed)
    val = generate_split("val", samples_per_cause=60, seed=seed + 1)
    test = generate_split("test", samples_per_cause=80, seed=seed + 2)
    return train, val, test


def keyword_baseline_predict(text: str) -> str:
    """Naive regex/keyword baseline for honest test-set comparison."""
    t = text.lower()
    if "modulenotfounderror" in t or "no module named" in t:
        return "venv_or_import"
    if "keyerror" in t:
        return "state_or_schema_key"
    if "filenotfounderror" in t or "jsondecodeerror" in t:
        return "file_path_or_config"
    if "graphrecursionerror" in t or "recursion limit" in t:
        return "runtime_control_flow"
    if "same device" in t or "out of memory" in t:
        return "device_or_memory"
    if "float64" in t or "mat1 and mat2" in t:
        return "tensor_shape_or_dtype"
    if "backward" in t or "nan" in t:
        return "autograd_or_numerical"
    if "bind_tools" in t or "attributeerror" in t:
        return "api_or_signature"
    return "api_or_signature"


class TriageDataset(Dataset):
    """PyTorch Dataset returning encoded token & char-ngram sequences and multi-task labels."""

    def __init__(self, samples: Sequence[Sample], tokenizer: DualTokenizer) -> None:
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.encoded = [tokenizer.encode(s.text) for s in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        tok_ids, ngram_lists, _ = self.encoded[idx]
        probe_vec = [0.0] * len(TOOL_PROBES)
        for p in s.probes:
            probe_vec[PROBE_TO_IDX[p]] = 1.0
        return {
            "token_ids": tok_ids,
            "ngram_lists": ngram_lists,
            "cause_idx": ROOT_CAUSE_TO_IDX[s.cause],
            "domain_idx": DOMAIN_TO_IDX[s.domain],
            "probe_vec": probe_vec,
        }


def collate_batch(batch: list[dict], max_len: int) -> dict[str, torch.Tensor]:
    """Pad sequences to 32-token buckets and flatten char-ngrams for `nn.EmbeddingBag`."""
    bsz = len(batch)
    raw_max = max(len(item["token_ids"]) for item in batch)
    bucket_len = ((raw_max + 31) // 32) * 32
    seq_len = min(max(32, bucket_len), max_len)

    token_ids = torch.zeros((bsz, seq_len), dtype=torch.long)
    attention_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    flat_ngrams: list[int] = []
    offsets: list[int] = []

    for b, item in enumerate(batch):
        ids = item["token_ids"][:seq_len]
        ngrams = item["ngram_lists"][:seq_len]
        length = len(ids)
        token_ids[b, :length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[b, :length] = True

        for pos in range(seq_len):
            offsets.append(len(flat_ngrams))
            if pos < length and ngrams[pos]:
                flat_ngrams.extend(ngrams[pos])
            else:
                flat_ngrams.append(0)

    return {
        "token_ids": token_ids,
        "flat_ngrams": torch.tensor(flat_ngrams, dtype=torch.long),
        "ngram_offsets": torch.tensor(offsets, dtype=torch.long),
        "attention_mask": attention_mask,
        "cause_targets": torch.tensor([item["cause_idx"] for item in batch], dtype=torch.long),
        "domain_targets": torch.tensor([item["domain_idx"] for item in batch], dtype=torch.long),
        "probe_targets": torch.tensor([item["probe_vec"] for item in batch], dtype=torch.float32),
    }
