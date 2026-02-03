# llmsh

Minimal CLI that streams chat completions from an HTTP endpoint.

## Install

```bash
pip install -e .
```

## Usage

```bash
llmsh "Hello"
```

Use `-n` or `--new` to start a fresh session. Session history is kept in a temp file between runs.
