"""PyTrace: LangGraph diagnostic & debugging agent powered by a trained PyTorch 2.15 model."""

from __future__ import annotations

import argparse
import json
import operator
from pathlib import Path
import sys
from typing import Annotated, Literal
import urllib.request

from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from pytrace.inference import DEFAULT_CHECKPOINT_PATH, TriagePredictor
from pytrace.schema import CAUSE_METADATA
from pytrace.tools import (
    AGENT_TOOLS,
    _check_torch_mps_impl,
    _run_python_script_capture_impl,
    run_targeted_probes,
    set_workspace_root,
)

DEFAULT_MODEL_NAME = "gemma4:e2b-mlx"
DEFAULT_EVAL_REPORT = Path(__file__).resolve().parent / "artifacts" / "eval_report.json"

_PREDICTOR_CACHE: dict[str, TriagePredictor] = {}
_TOOLS_BY_NAME = {t.name: t for t in AGENT_TOOLS}


def get_predictor(checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH) -> TriagePredictor:
    key = str(Path(checkpoint_path).resolve())
    if key not in _PREDICTOR_CACHE:
        _PREDICTOR_CACHE[key] = TriagePredictor(checkpoint_path=checkpoint_path)
    return _PREDICTOR_CACHE[key]


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    raw_input: str
    triage: dict
    probe_evidence: str
    llm_steps: int
    offline: bool
    model_name: str


def _is_ollama_available(timeout: float = 1.5) -> bool:
    for host in ("http://localhost:11434/api/tags", "http://127.0.0.1:11434/api/tags"):
        try:
            with urllib.request.urlopen(host, timeout=timeout) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


def _format_offline_report(triage: dict, probe_evidence: str, note: str | None = None) -> str:
    cause = triage["root_cause"]
    guide = CAUSE_METADATA[cause]
    top_causes = ", ".join(f"{name} ({prob:.1%})" for name, prob in triage["top_causes"])
    probes = ", ".join(f"{name} ({prob:.2f})" for name, prob in triage["recommended_probes"])
    highlights = ", ".join(f"`{tok}` ({score:.3f})" for tok, score in triage["attention_highlights"][:6])
    checks = "\n".join(f"  {i + 1}. {item}" for i, item in enumerate(guide.checks))

    header = (
        f"## PyTrace Neural Diagnosis (`{triage['device']}`, {triage['latency_ms']:.2f} ms)\n"
        f"- **Root Cause**: `{cause}` — {guide.title} ({triage['root_cause_confidence']:.1%})\n"
        f"- **Runner-up Causes**: {top_causes}\n"
        f"- **Domain**: `{triage['domain']}` ({triage['domain_confidence']:.1%})\n"
        f"- **Recommended Probes**: {probes}\n"
        f"- **Attention Highlights**: {highlights or 'n/a'}\n"
    )
    if note:
        header += f"- **Mode Note**: {note}\n"
    return (
        f"{header}\n"
        f"### Guidance\n{guide.summary}\n{checks}\n\n"
        f"### Automated Workspace Probe Evidence\n```text\n{probe_evidence}\n```"
    )


def neural_triage_node(state: AgentState) -> dict:
    """Run trained PyTorch 2.15 TriageTransformer on MPS/CPU."""
    predictor = get_predictor()
    result = predictor.predict(state["raw_input"])
    return {"triage": result.model_dump()}


def targeted_probe_node(state: AgentState) -> dict:
    """Execute deterministic workspace probes selected by the PyTorch model."""
    triage = state["triage"]
    probe_names = [name for name, _ in triage["recommended_probes"][:3]]
    evidence = run_targeted_probes(probe_names, triage["extracted_paths"])
    return {"probe_evidence": evidence}


def route_after_probe(state: AgentState) -> Literal["llm_reasoner", "deterministic_diagnose"]:
    if state.get("offline", False):
        return "deterministic_diagnose"
    if not _is_ollama_available():
        return "deterministic_diagnose"
    return "llm_reasoner"


def deterministic_diagnose_node(state: AgentState) -> dict:
    note = (
        "Offline mode requested."
        if state.get("offline", False)
        else "Local Ollama daemon not reachable; returned neural + probe diagnosis."
    )
    report = _format_offline_report(state["triage"], state["probe_evidence"], note=note)
    return {"messages": [AIMessage(content=report)]}


def llm_reasoner_node(state: AgentState) -> dict:
    """Grounded reasoning step combining PyTorch neural triage, probe evidence, and Ollama tools."""
    triage = state["triage"]
    guide = CAUSE_METADATA[triage["root_cause"]]
    step_num = state.get("llm_steps", 0)
    model_name = state.get("model_name") or DEFAULT_MODEL_NAME

    system_prompt = (
        "You are PyTrace, a focused local Python/PyTorch/LangGraph debugging agent.\n"
        "A trained PyTorch 2.15 TriageTransformer model already classified the issue and "
        "automated workspace probes collected ground-truth context.\n"
        "Use ONLY verified facts from the probe evidence and tool outputs. Do not invent file paths or APIs.\n"
        "Explain the root cause concisely and provide the exact code or command fix.\n\n"
        f"=== PyTorch Neural Triage ({triage['device']}, {triage['latency_ms']:.2f} ms) ===\n"
        f"Root cause: {triage['root_cause']} (confidence={triage['root_cause_confidence']:.1%})\n"
        f"Top candidates: {triage['top_causes']}\n"
        f"Domain: {triage['domain']} ({triage['domain_confidence']:.1%})\n"
        f"High-attention tokens: {triage['attention_highlights'][:6]}\n"
        f"Checklist: {guide.checks}\n\n"
        f"=== Automated Workspace Probe Evidence ===\n{state['probe_evidence']}"
    )

    try:
        llm = ChatOllama(model=model_name, temperature=0)
        # Allow tool calls on steps 0..2; force final synthesis on step 3+
        runnable = llm.bind_tools(AGENT_TOOLS) if step_num < 3 else llm
        history = list(state.get("messages", []))
        if not history:
            history = [HumanMessage(content=state["raw_input"])]
        response = runnable.invoke([SystemMessage(content=system_prompt)] + history)
        return {"messages": [response], "llm_steps": step_num + 1}
    except Exception as exc:
        fallback = _format_offline_report(
            triage,
            state["probe_evidence"],
            note=f"Ollama invocation fallback ({exc}).",
        )
        return {"messages": [AIMessage(content=fallback)], "llm_steps": step_num + 1}


def tool_node(state: AgentState) -> dict:
    """Execute requested workspace diagnostic tools."""
    results: list[ToolMessage] = []
    last_msg = state["messages"][-1]
    for tc in getattr(last_msg, "tool_calls", []):
        tool_fn = _TOOLS_BY_NAME.get(tc["name"])
        if tool_fn is None:
            observation = f"Unknown tool: {tc['name']}"
        else:
            try:
                observation = tool_fn.invoke(tc["args"])
            except Exception as exc:
                observation = f"Tool {tc['name']} error: {exc}"
        results.append(ToolMessage(content=str(observation), tool_call_id=tc["id"]))
    return {"messages": results}


def should_continue(state: AgentState) -> Literal["tool_node", "__end__"]:
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None) and state.get("llm_steps", 0) < 4:
        return "tool_node"
    return END


def build_agent_graph():
    builder = StateGraph(AgentState)
    builder.add_node("neural_triage", neural_triage_node)
    builder.add_node("targeted_probe", targeted_probe_node)
    builder.add_node("llm_reasoner", llm_reasoner_node)
    builder.add_node("tool_node", tool_node)
    builder.add_node("deterministic_diagnose", deterministic_diagnose_node)

    builder.add_edge(START, "neural_triage")
    builder.add_edge("neural_triage", "targeted_probe")
    builder.add_conditional_edges(
        "targeted_probe",
        route_after_probe,
        {
            "llm_reasoner": "llm_reasoner",
            "deterministic_diagnose": "deterministic_diagnose",
        },
    )
    builder.add_conditional_edges(
        "llm_reasoner",
        should_continue,
        {
            "tool_node": "tool_node",
            "__end__": END,
        },
    )
    builder.add_edge("tool_node", "llm_reasoner")
    builder.add_edge("deterministic_diagnose", END)
    return builder.compile()


agent = build_agent_graph()


def diagnose(
    query: str,
    *,
    offline: bool = False,
    model_name: str = DEFAULT_MODEL_NAME,
    workspace: Path | str | None = None,
) -> dict:
    """Run the full PyTrace agent on a traceback or debugging query."""
    if workspace is not None:
        set_workspace_root(workspace)
    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "raw_input": query,
        "triage": {},
        "probe_evidence": "",
        "llm_steps": 0,
        "offline": offline,
        "model_name": model_name,
    }
    return agent.invoke(initial_state)


def diagnose_file(
    file_path: str,
    *,
    offline: bool = False,
    model_name: str = DEFAULT_MODEL_NAME,
    workspace: Path | str | None = None,
) -> dict:
    """Execute a workspace Python file under .venv, capture output/traceback, and diagnose it."""
    if workspace is not None:
        set_workspace_root(workspace)
    run_output = _run_python_script_capture_impl(file_path)
    # Extract clean STDERR/traceback for the neural triage encoder while passing full context to the reasoner.
    stderr_marker = "STDERR:\n"
    if stderr_marker in run_output:
        stderr_part = run_output.split(stderr_marker, 1)[1].strip()
        neural_text = f"{file_path}\n{stderr_part}" if stderr_part and stderr_part != "(empty)" else run_output
    else:
        neural_text = run_output
    prompt = f"Diagnose the execution of `{file_path}`:\n\n{run_output}"
    initial_state: AgentState = {
        "messages": [HumanMessage(content=prompt)],
        "raw_input": neural_text,
        "triage": {},
        "probe_evidence": "",
        "llm_steps": 0,
        "offline": offline,
        "model_name": model_name,
    }
    return agent.invoke(initial_state)


def _print_eval_summary() -> None:
    if not DEFAULT_EVAL_REPORT.exists():
        print("No eval_report.json found. Run `.venv/bin/python -m pytrace.train` first.")
        return
    report = json.loads(DEFAULT_EVAL_REPORT.read_text(encoding="utf-8"))
    cause = report["test_metrics"]["cause"]
    base = report["keyword_baseline_test"]
    print(
        f"Model: TriageTransformer ({report['parameters']:,} params, device={report['device']})\n"
        f"Test Root-Cause Acc={cause['accuracy']:.4f}, Macro-F1={cause['macro_f1']:.4f} "
        f"(vs Keyword Baseline Acc={base['accuracy']:.4f}, Macro-F1={base['macro_f1']:.4f})\n"
        f"Domain Acc={report['test_metrics']['domain']['accuracy']:.4f} | "
        f"Probe Micro-F1={report['test_metrics']['probe_micro_f1']:.4f} | "
        f"Latency(ms)={report['latency_ms']}"
    )


def run_repl(offline: bool = False, model_name: str = DEFAULT_MODEL_NAME) -> None:
    print("PyTrace Diagnostic Agent (PyTorch 2.15 MPS + LangGraph)")
    print("Paste an error/traceback (end multiline with an empty line), or use:")
    print("  /file <path.py>  |  /mps  |  /eval  |  /offline  |  /quit\n")
    mode_offline = offline
    while True:
        try:
            first = input(f"pytrace[{'offline' if mode_offline else model_name}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting PyTrace.")
            break
        if not first:
            continue
        if first in {"/quit", "/exit"}:
            break
        if first == "/mps":
            print(_check_torch_mps_impl())
            continue
        if first == "/eval":
            _print_eval_summary()
            continue
        if first == "/offline":
            mode_offline = not mode_offline
            print(f"Offline mode: {mode_offline}")
            continue
        if first.startswith("/file "):
            target = first[6:].strip()
            res = diagnose_file(target, offline=mode_offline, model_name=model_name)
            print("\n" + res["messages"][-1].content + "\n")
            continue

        lines = [first]
        if "Traceback" in first or first.endswith(":"):
            while True:
                try:
                    nxt = input("... ")
                except EOFError:
                    break
                if not nxt.strip():
                    break
                lines.append(nxt)
        query = "\n".join(lines)
        res = diagnose(query, offline=mode_offline, model_name=model_name)
        print("\n" + res["messages"][-1].content + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTrace diagnostic agent powered by PyTorch 2.15 & LangGraph.")
    parser.add_argument("-q", "--query", type=str, default=None, help="Traceback or bug description to diagnose.")
    parser.add_argument("-f", "--file", type=str, default=None, help="Run a workspace .py file and diagnose it.")
    parser.add_argument("--offline", action="store_true", help="Use only the PyTorch TriageTransformer + probes.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="Local Ollama model name.")
    parser.add_argument("--workspace", type=str, default=None, help="Workspace root directory.")
    args = parser.parse_args()

    if args.workspace:
        set_workspace_root(args.workspace)

    if args.file:
        result = diagnose_file(args.file, offline=args.offline, model_name=args.model)
        print(result["messages"][-1].content)
    elif args.query:
        result = diagnose(args.query, offline=args.offline, model_name=args.model)
        print(result["messages"][-1].content)
    else:
        run_repl(offline=args.offline, model_name=args.model)


if __name__ == "__main__":
    main()
