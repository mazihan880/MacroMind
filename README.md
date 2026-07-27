<div align="center">

# MacroMind

</div>

<p align="center">
  <img src="assets/macromind_pipeline.png" alt="MacroMind method overview" width="100%">
</p>

## Demo 🎬✨

[![MacroMind demo](demo/MacroMind_demo.gif)](demo/MacroMind_demo.mp4)

## Overview

MacroMind separates decisions that benefit from language-model reasoning from
constraints that must remain exact. Six physical-design roles propose and
revise typed inter-macro relations. The RPCG records the accepted structure,
and CQA realizes it as legal macro coordinates.

| Layer | Function |
| --- | --- |
| **Structural reasoning** | Physical-design roles propose, critique, and revise shared design intent. |
| **RPCG** | Typed relations preserve the structure selected across roles. |
| **CQA** | A deterministic physical layer maps accepted relations to legal geometry. |

## Quick Start

Install the package:

```bash
python -m pip install -e .
```

Set the model backend and prepared-design integration, then launch the script:

```bash
export MACROMIND_API_ENDPOINT="https://your-endpoint.example/v1/chat/completions"
export MACROMIND_MODEL="your-model"
export MACROMIND_API_KEY="your-key"
export MACROMIND_INTEGRATION="your_package:build"

bash scripts/run_macromind.sh --output result.json
```

One backend serves all roles by default. Individual roles may use separate
models or endpoints through the same script:

```bash
bash scripts/run_macromind.sh \
  --role-model Timing="$TIMING_MODEL" \
  --role-model Congestion="$CONGESTION_MODEL" \
  --output result.json
```
