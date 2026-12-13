"""Label taxonomy, metadata, and structured schemas for PyTrace."""

from __future__ import annotations

from dataclasses import dataclass
from pydantic import BaseModel, Field

ROOT_CAUSES: tuple[str, ...] = (
    "venv_or_import",
    "api_or_signature",
    "state_or_schema_key",
    "tensor_shape_or_dtype",
    "device_or_memory",
    "autograd_or_numerical",
    "file_path_or_config",
    "runtime_control_flow",
)

DOMAINS: tuple[str, ...] = (
    "pytorch",
    "langchain_langgraph",
    "python_env",
    "general_python",
)

TOOL_PROBES: tuple[str, ...] = (
    "inspect_file_ast",
    "check_python_env",
    "check_hardware_mps",
    "inspect_config_files",
    "run_repro_check",
)

ROOT_CAUSE_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ROOT_CAUSES)}
DOMAIN_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(DOMAINS)}
PROBE_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(TOOL_PROBES)}


@dataclass(frozen=True)
class CauseGuide:
    """Human-readable guidance and default probes for each root-cause class."""

    title: str
    summary: str
    default_probes: tuple[str, ...]
    checks: tuple[str, ...]


CAUSE_METADATA: dict[str, CauseGuide] = {
    "venv_or_import": CauseGuide(
        title="Virtual Environment or Import Resolution Failure",
        summary="The active Python interpreter cannot locate or import the requested package or symbol.",
        default_probes=("check_python_env", "inspect_config_files"),
        checks=(
            "Verify `sys.executable` matches the workspace `.venv/bin/python` interpreter.",
            "Check `requirements.txt` and installed packages via `importlib.metadata`.",
            "Check for local filename shadowing (e.g., `torch.py` or `langchain.py`) or circular imports.",
        ),
    ),
    "api_or_signature": CauseGuide(
        title="API Usage, Argument Type, or Signature Mismatch",
        summary="A function, method, or LangChain/PyTorch API received an incompatible object type, wrong arity, or invalid attribute.",
        default_probes=("inspect_file_ast", "run_repro_check"),
        checks=(
            "Inspect the call site arguments and verify expected types (e.g., passing a list vs dict to `bind_tools`).",
            "Check method names and installed library version compatibility.",
            "Verify helper function signatures and callable return types.",
        ),
    ),
    "state_or_schema_key": CauseGuide(
        title="State Dictionary, TypedDict, or Schema Key Mismatch",
        summary="A dictionary lookup, LangGraph state key, or Pydantic schema validation failed due to missing or misspelled keys.",
        default_probes=("inspect_file_ast", "inspect_config_files"),
        checks=(
            "Compare dictionary/TypedDict key names across nodes (e.g., `messages` vs `message`, `llm_calls` vs `llm_call`).",
            "Check Pydantic field names, required fields, and nested payload structure.",
            "Verify `.get()` defaults or schema validators when keys are optional.",
        ),
    ),
    "tensor_shape_or_dtype": CauseGuide(
        title="PyTorch Tensor Shape, Rank, or Dtype Mismatch",
        summary="Tensor dimensions, broadcast shapes, or scalar dtypes (such as `float64` on MPS) are incompatible with the operation.",
        default_probes=("inspect_file_ast", "check_hardware_mps"),
        checks=(
            "Log `.shape`, `.dtype`, and `.ndim` right before the failing op.",
            "Ensure tensors on Apple Silicon MPS use `torch.float32` / `bfloat16` / `float16` rather than `float64`.",
            "Verify linear layer `in_features`, attention head dimensions, and `.contiguous()` before `.view()`.",
        ),
    ),
    "device_or_memory": CauseGuide(
        title="Accelerator Device Mismatch or Memory Pressure",
        summary="Tensors/modules reside on different devices (CPU vs MPS) or exceed available unified/accelerator memory.",
        default_probes=("check_hardware_mps", "inspect_file_ast"),
        checks=(
            "Confirm both model weights and input tensors are moved to the same `torch.device` (`mps` or `cpu`).",
            "Inspect batch size, sequence length, and `torch.accelerator.memory_allocated()`.",
            "Release unused tensors or call `torch.mps.empty_cache()` between heavy runs.",
        ),
    ),
    "autograd_or_numerical": CauseGuide(
        title="Autograd Graph or Numerical Instability Error",
        summary="In-place tensor edits, missing `zero_grad()`, double backward passes, or exploding/NaN gradients broke training.",
        default_probes=("inspect_file_ast", "check_hardware_mps"),
        checks=(
            "Check for in-place operations (`+=`, `relu_()`, slice assignment) on tensors requiring grad.",
            "Confirm `optimizer.zero_grad(set_to_none=True)` and `torch.no_grad()` during validation.",
            "Check learning rate warmup, gradient clipping (`clip_grad_norm_`), and non-finite inputs (`torch.isfinite`).",
        ),
    ),
    "file_path_or_config": CauseGuide(
        title="File Path, Working Directory, or Configuration Parse Error",
        summary="A file, checkpoint, MCP JSON, or YAML/JSON configuration could not be opened or parsed.",
        default_probes=("inspect_config_files", "inspect_file_ast"),
        checks=(
            "Verify relative vs absolute paths and current working directory.",
            "Validate JSON/YAML syntax, trailing commas, and required config keys.",
            "Confirm read/write permissions and existence of parent directories.",
        ),
    ),
    "runtime_control_flow": CauseGuide(
        title="Runtime Control Flow, Async, or Graph Recursion Error",
        summary="Execution hit an unexpected `None`, recursion limit / graph cycle, timeout, or async event-loop misuse.",
        default_probes=("inspect_file_ast", "run_repro_check"),
        checks=(
            "Verify every code path returns the expected value rather than implicitly returning `None`.",
            "Inspect LangGraph conditional edges and step caps to prevent unbounded loops.",
            "Verify `async def` functions are awaited and not called inside an already-running event loop incorrectly.",
        ),
    ),
}


class TriageResult(BaseModel):
    """Structured neural triage prediction from `TriageTransformer`."""

    root_cause: str
    root_cause_confidence: float = Field(ge=0.0, le=1.0)
    top_causes: list[tuple[str, float]]
    domain: str
    domain_confidence: float = Field(ge=0.0, le=1.0)
    recommended_probes: list[tuple[str, float]]
    attention_highlights: list[tuple[str, float]]
    extracted_paths: list[str]
    latency_ms: float
    device: str
