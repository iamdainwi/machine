"""Safe workspace and environment diagnostic tools for the PyTrace LangGraph agent."""

from __future__ import annotations

import ast
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import yaml

from langchain.tools import tool
import torch

_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
_SKIP_DIRS = {".venv", "__pycache__", ".git", ".mypy_cache", ".pytest_cache", "node_modules", "artifacts"}


def set_workspace_root(path: Path | str) -> None:
    global _WORKSPACE_ROOT
    _WORKSPACE_ROOT = Path(path).resolve()


def get_workspace_root() -> Path:
    return _WORKSPACE_ROOT


def _strip_line_suffix(raw_path: str) -> tuple[str, int | None]:
    m = re.match(r"^(.*?):(\d+)$", raw_path.strip())
    if m:
        return m.group(1), int(m.group(2))
    return raw_path.strip(), None


def _resolve_workspace_path(raw_path: str) -> Path:
    clean_str, _ = _strip_line_suffix(raw_path)
    root = get_workspace_root()
    candidate = Path(clean_str)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()
        if not resolved.exists():
            # Fallback: search by filename inside workspace (excluding skipped dirs)
            name = Path(clean_str).name
            for p in root.rglob(name):
                if not any(part in _SKIP_DIRS for part in p.parts):
                    resolved = p.resolve()
                    break
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path '{raw_path}' resolves outside workspace root {root}") from exc
    return resolved


def _read_lines_impl(path: str, start_line: int = 1, end_line: int = 120) -> str:
    _, focus_line = _strip_line_suffix(path)
    resolved = _resolve_workspace_path(path)
    if not resolved.exists():
        return f"File not found in workspace: {path}"
    lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
    if focus_line is not None and start_line == 1 and end_line == 120:
        start_line = max(1, focus_line - 20)
        end_line = min(len(lines), focus_line + 25)
    start_idx = max(1, start_line)
    end_idx = min(len(lines), max(start_idx, min(end_line, start_idx + 149)))
    numbered = [f"{i}: {lines[i - 1]}" for i in range(start_idx, end_idx + 1)]
    rel = resolved.relative_to(get_workspace_root())
    return f"File: {rel} (lines {start_idx}-{end_idx} of {len(lines)})\n" + "\n".join(numbered)


def _syntax_and_ast_check_impl(path: str) -> str:
    resolved = _resolve_workspace_path(path)
    if not resolved.exists():
        return f"File not found in workspace: {path}"
    source = resolved.read_text(encoding="utf-8", errors="replace")
    rel = resolved.relative_to(get_workspace_root())
    try:
        tree = ast.parse(source, filename=str(rel))
    except SyntaxError as exc:
        return f"SyntaxError in {rel} at line {exc.lineno}, col {exc.offset}: {exc.msg}\n  {exc.text or ''}"

    imports: list[str] = []
    defs: list[str] = []
    typed_dicts: dict[str, list[str]] = {}
    warnings: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = ", ".join(alias.name for alias in node.names)
            imports.append(f"{mod}: {names}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.append(f"def {node.name}(line {node.lineno})")
        elif isinstance(node, ast.ClassDef):
            defs.append(f"class {node.name}(line {node.lineno})")
            base_names = [getattr(b, "id", "") for b in node.bases]
            if "TypedDict" in base_names:
                fields = [
                    stmt.target.id
                    for stmt in node.body
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
                ]
                typed_dicts[node.name] = fields
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"tensor", "zeros", "ones", "randn"}:
                for kw in node.keywords:
                    if kw.arg == "dtype" and ast.unparse(kw.value) in {"torch.float64", "torch.double"}:
                        warnings.append(f"Line {node.lineno}: float64 dtype used (unsupported on Apple MPS).")

    parts = [
        f"AST check OK for {rel} ({len(source.splitlines())} lines).",
        f"Imports: {', '.join(imports[:12]) if imports else 'none'}",
        f"Symbols: {', '.join(defs[:15]) if defs else 'none'}",
    ]
    if typed_dicts:
        parts.append(f"TypedDict schemas: {typed_dicts}")
    if warnings:
        parts.append("Static warnings: " + " | ".join(warnings))
    return "\n".join(parts)


def _check_venv_packages_impl(packages: str = "") -> str:
    root = get_workspace_root()
    venv_python = root / ".venv" / "bin" / "python"
    requested = [p.strip() for p in packages.split(",") if p.strip()] or [
        "torch",
        "numpy",
        "langchain",
        "langchain-core",
        "langchain-ollama",
        "langgraph",
        "pydantic",
        "matplotlib",
    ]
    versions: list[str] = []
    for pkg in requested:
        try:
            versions.append(f"{pkg}=={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            versions.append(f"{pkg}=MISSING")
    return (
        f"Active sys.executable: {sys.executable}\n"
        f"Python version: {sys.version.split()[0]}\n"
        f"Workspace .venv python exists: {venv_python.exists()} ({venv_python})\n"
        f"Installed packages: {', '.join(versions)}"
    )


def _check_torch_mps_impl() -> str:
    mps_avail = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()
    accel = str(torch.accelerator.current_accelerator()) if torch.accelerator.is_available() else "cpu"
    details = [
        f"PyTorch: {torch.__version__}",
        f"Current accelerator: {accel}",
        f"MPS built={mps_built}, available={mps_avail}",
    ]
    if mps_avail:
        try:
            x = torch.ones((4, 4), dtype=torch.float32, device="mps")
            y = (x + 2.0).sum().item()
            alloc_mb = torch.mps.current_allocated_memory() / (1024 * 1024)
            driver_mb = torch.mps.driver_allocated_memory() / (1024 * 1024)
            details.append(
                f"MPS float32 sanity op OK (sum={y:.1f}); allocated={alloc_mb:.2f} MiB, driver={driver_mb:.2f} MiB"
            )
        except Exception as exc:
            details.append(f"MPS test failed: {exc}")
    return "\n".join(details)


def _inspect_config_files_impl(filename: str = "") -> str:
    root = get_workspace_root()
    if filename:
        resolved = _resolve_workspace_path(filename)
        if not resolved.exists():
            return f"Config file not found: {filename}"
        text = resolved.read_text(encoding="utf-8", errors="replace")
        rel = resolved.relative_to(root)
        validation = "raw text"
        if resolved.suffix == ".json":
            try:
                json.loads(text)
                validation = "valid JSON"
            except json.JSONDecodeError as exc:
                validation = f"INVALID JSON: {exc}"
        elif resolved.suffix in {".yaml", ".yml"}:
            try:
                yaml.safe_load(text)
                validation = "valid YAML"
            except yaml.YAMLError as exc:
                validation = f"INVALID YAML: {exc}"
        preview = "\n".join(text.splitlines()[:80])
        return f"Config: {rel} ({validation})\n{preview}"

    found = []
    for ext in ("requirements.txt", "*.json", "*.yaml", "*.yml", "*.toml"):
        for p in root.glob(ext):
            if p.is_file():
                found.append(p.name)
    req_file = root / "requirements.txt"
    req_preview = ""
    if req_file.exists():
        req_lines = req_file.read_text(encoding="utf-8", errors="replace").splitlines()
        req_preview = "\nrequirements.txt sample: " + ", ".join(req_lines[:15])
    return f"Workspace config files: {', '.join(sorted(found)) or 'none'}{req_preview}"


def _search_workspace_files_impl(pattern: str, glob: str = "*.py") -> str:
    root = get_workspace_root()
    try:
        regex = re.compile(pattern)
    except re.error:
        regex = re.compile(re.escape(pattern))

    hits: list[str] = []
    for p in sorted(root.rglob(glob)):
        if not p.is_file() or any(part in _SKIP_DIRS for part in p.parts):
            continue
        rel = p.relative_to(root)
        for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if regex.search(line):
                hits.append(f"{rel}:{idx}: {line.strip()}")
                if len(hits) >= 25:
                    return "\n".join(hits)
    return "\n".join(hits) if hits else f"No matches for '{pattern}' in {glob} files."


def _run_python_script_capture_impl(path: str) -> str:
    resolved = _resolve_workspace_path(path)
    if not resolved.exists():
        return f"File not found in workspace: {path}"
    if resolved.suffix != ".py":
        return f"Refusing to run non-Python file: {resolved.name}"
    root = get_workspace_root()
    venv_py = root / ".venv" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.exists() else sys.executable
    try:
        proc = subprocess.run(
            [py_exe, str(resolved)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        return f"Execution of {resolved.name} timed out after 15s."

    stdout = proc.stdout.strip()[-2000:] if proc.stdout else "(empty)"
    stderr = proc.stderr.strip()[-2500:] if proc.stderr else "(empty)"
    return f"Executed: {py_exe} {resolved.relative_to(root)}\nExit code: {proc.returncode}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"


def run_targeted_probes(probes: list[str], extracted_paths: list[str]) -> str:
    """Deterministically execute the top neural-recommended probes for workspace grounding."""
    sections: list[str] = []
    py_targets = [p for p in extracted_paths if _strip_line_suffix(p)[0].endswith(".py")]
    cfg_targets = [p for p in extracted_paths if not _strip_line_suffix(p)[0].endswith(".py")]

    for probe in probes:
        try:
            if probe == "inspect_file_ast":
                if py_targets:
                    target = py_targets[0]
                    sections.append(_syntax_and_ast_check_impl(target))
                    sections.append(_read_lines_impl(target))
                else:
                    sections.append(_search_workspace_files_impl("def |class ", "*.py"))
            elif probe == "check_python_env":
                sections.append(_check_venv_packages_impl())
            elif probe == "check_hardware_mps":
                sections.append(_check_torch_mps_impl())
            elif probe == "inspect_config_files":
                target_cfg = cfg_targets[0] if cfg_targets else ""
                sections.append(_inspect_config_files_impl(target_cfg))
            elif probe == "run_repro_check":
                if py_targets:
                    sections.append(_syntax_and_ast_check_impl(py_targets[0]))
                else:
                    sections.append("No Python file specified for reproduction check.")
        except Exception as exc:
            sections.append(f"Probe '{probe}' note: {exc}")

    return "\n\n---\n\n".join(sections) if sections else "No automatic workspace probes triggered."


@tool
def inspect_python_file(path: str, start_line: int = 1, end_line: int = 120) -> str:
    """Read numbered source lines from a file inside the workspace (supports path:line)."""
    return _read_lines_impl(path, start_line=start_line, end_line=end_line)


@tool
def syntax_and_ast_check(path: str) -> str:
    """Parse a workspace Python file's AST for syntax errors, imports, TypedDict keys, and MPS dtype pitfalls."""
    return _syntax_and_ast_check_impl(path)


@tool
def check_venv_packages(packages: str = "") -> str:
    """Inspect active Python executable, .venv presence, and installed package versions."""
    return _check_venv_packages_impl(packages)


@tool
def check_torch_mps() -> str:
    """Check PyTorch version, Apple Silicon MPS availability, memory usage, and float32 tensor execution."""
    return _check_torch_mps_impl()


@tool
def inspect_config_files(filename: str = "") -> str:
    """List workspace config files or read and validate JSON/YAML/requirements files."""
    return _inspect_config_files_impl(filename)


@tool
def search_workspace_files(pattern: str, glob: str = "*.py") -> str:
    """Search workspace source files matching a regex/substring pattern."""
    return _search_workspace_files_impl(pattern, glob=glob)


@tool
def run_python_script_capture(path: str) -> str:
    """Run a workspace Python script under .venv with a 15s timeout and capture stdout/stderr/traceback."""
    return _run_python_script_capture_impl(path)


AGENT_TOOLS = [
    inspect_python_file,
    syntax_and_ast_check,
    check_venv_packages,
    check_torch_mps,
    inspect_config_files,
    search_workspace_files,
    run_python_script_capture,
]
