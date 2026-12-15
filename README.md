# PyTrace

A local Python / PyTorch / LangGraph diagnostic and debugging agent built for Apple Silicon (**PyTorch 2.15.0 MPS**, 24 GiB unified memory) and **LangGraph 1.3.3** + **ChatOllama** (`gemma4:e2b-mlx`).

## Architecture

1. **Trained PyTorch 2.15 Model (`pytrace/model.py`) — `TriageTransformer` (1,214,994 parameters)**
   - **Tokenizer (`pytrace/tokenizer.py`)**: Dual subword vocabulary (`min_freq=2`, fitted only on training data) + deterministic character 3-gram hashing (`nn.EmbeddingBag`) with head+tail truncation (`max_len=160`) so long tracebacks retain the final exception line.
   - **Encoder**: 3-layer Pre-`RMSNorm` Transformer (`d_model=128`, `n_heads=4`, `d_ff=320`, `F.scaled_dot_product_attention`, `SwiGLU`, token dropout `0.15`, residual dropout `0.25`) + masked additive **Attention Pooling** that exposes token-level importance scores.
   - **Multi-Task Heads**:
     1. **8-class Root Cause** (`venv_or_import`, `api_or_signature`, `state_or_schema_key`, `tensor_shape_or_dtype`, `device_or_memory`, `autograd_or_numerical`, `file_path_or_config`, `runtime_control_flow`)
     2. **4-class Framework Domain** (`pytorch`, `langchain_langgraph`, `python_env`, `general_python`)
     3. **5-signal Diagnostic Probe Selector** (`inspect_file_ast`, `check_python_env`, `check_hardware_mps`, `inspect_config_files`, `run_repro_check`)

2. **LangGraph Diagnostic Agent (`agent.py`, `pytrace/tools.py`)**
   - `neural_triage`: Runs `TriageTransformer` on Apple M3 MPS (~1.44 ms/query; ~0.51 ms/query on CPU) and extracts mentioned file paths/line numbers and attention highlights.
   - `targeted_probe`: Deterministically runs the top neural-recommended read-only probes (AST check, file snippet reader, `.venv` package check, PyTorch MPS check, config validator) to ground the reasoner.
   - `llm_reasoner` <-> `tool_node`: Connects `ChatOllama(model="gemma4:e2b-mlx")` with bounded workspace diagnostic tools (capped at 4 steps), or falls back cleanly to `deterministic_diagnose` in `--offline` mode or when Ollama is unavailable.

## Usage

Activate the environment or invoke `.venv/bin/python` directly:

```bash
# Train & evaluate TriageTransformer on Apple Silicon MPS
.venv/bin/python -m pytrace.train

# Run the test suite. Trained checkpoints are not committed, so on a fresh clone
# run the training step above first; until then the model tests are skipped.
.venv/bin/python -m unittest discover -s tests -v

# Diagnose a traceback or bug description (with local Ollama + workspace tools)
.venv/bin/python agent.py -q "RuntimeError: Expected all tensors to be on the same device, cpu and mps:0"

# Execute a workspace Python script under .venv and diagnose any captured traceback
.venv/bin/python agent.py -f path/to/script.py

# Pure PyTorch + deterministic probe mode (no LLM daemon required)
.venv/bin/python agent.py --offline -q "KeyError: 'message' in tool_node"

# Interactive REPL
.venv/bin/python agent.py
```

## Verified Benchmark (Unseen-Template Test Split)

Evaluated on 640 held-out test samples using disjoint template families and disjoint entity pools (`train`: 3,200 / `val`: 480 / `test`: 640):

- **TriageTransformer (`mps`)**: Root-Cause Accuracy **93.28%**, Macro-F1 **0.9288**, Probe Micro-F1 **0.9129**, Domain Accuracy **69.53%**
- **Keyword Baseline**: Root-Cause Accuracy **62.50%**, Macro-F1 **0.6556**
- **Single-query inference latency**: **1.44 ms** (`mps`), **0.506 ms** (`cpu`)
- **Saved artifacts**: `artifacts/triage_transformer.pt`, `artifacts/eval_report.json`, `artifacts/training_curves.png`
