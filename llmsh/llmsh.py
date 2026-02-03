#!/usr/bin/env python3

import json
import os
import sys
import tempfile

import requests

URL = os.environ.get("LLMSH_URL", "http://localhost:9000/v1/chat/completions")
SESSION_FILE = os.environ.get(
    "LLMSH_SESSION_FILE",
    os.path.join(tempfile.gettempdir(), "llmsh_session.json")
)
SYSTEM_PROMPT = os.environ.get("LLMSH_SYSTEM_PROMPT",
                               "You are a helpful assistant for a terminal user. "
                               "Always reply as raw plain text suitable for a shell. "
                               "Never use Markdown or bullets. Do not emit emojis. "
                               "To request a highlighted word, wrap it in single backticks like `word`. "
                               "To request a highlighted sentence or block, wrap it in triple backticks with no language like ```important text```. "
                               "Do not use code fences for anything else. Commands should appear as plain lines (optionally prefixed with $) with no fencing. "
                               "I will convert these markers into ANSI/ASCII formatting for the terminal. Keep responses compact and single-purpose.")

SYSTEM_MESSAGE = {
    "role": "system",
    "content": (SYSTEM_PROMPT),
}

COLOR_MAPPING = {
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "white": "37",
}
COLOR_CODE = COLOR_MAPPING.get(
    os.environ.get("LLMSH_COLOR", "green").lower(),
    "32"
)  # default to green


class StreamingHighlighter:
    def __init__(self) -> None:
        self.buf: str = ""
        self.in_block = False
        self.in_inline = False

    def _c(self, text: str) -> str:
        return f"\x1b[1;{COLOR_CODE}m{text}\x1b[0m"

    def _render_inline(self, word: str) -> str:
        return self._c(word)

    def _render_block(self, content: str) -> str:
        content = content.strip("\n")
        if not content:
            return ""
        lines = content.splitlines()
        width = max(len(line) for line in lines)
        hbar = "-" * (width + 2)
        top = self._c(f"+{hbar}+")
        bottom = self._c(f"+{hbar}+")
        body = "\n".join(
            f"{self._c('|')} {line.ljust(width)} {self._c('|')}"
            for line in lines
        )
        return f"{top}\n{body}\n{bottom}"

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""

        self.buf += chunk
        out: list[str] = []

        while self.buf:
            if self.in_block:
                end = self.buf.find("```")
                if end == -1:
                    break  # wait for closing fence
                content = self.buf[:end]
                self.buf = self.buf[end + 3:]
                out.append(self._render_block(content))
                self.in_block = False
                continue

            if self.in_inline:
                end = self.buf.find("`")
                if end == -1:
                    break  # wait for closing backtick
                word = self.buf[:end]
                self.buf = self.buf[end + 1:]
                out.append(self._render_inline(word))
                self.in_inline = False
                continue

            next_block = self.buf.find("```")
            next_inline = self.buf.find("`")

            # choose the earliest marker that exists
            candidates = [c for c in (next_block, next_inline) if c != -1]
            if not candidates:
                out.append(self.buf)
                self.buf = ""
                break

            marker = min(candidates)
            if marker == next_block:
                out.append(self.buf[:marker])
                self.buf = self.buf[marker + 3:]
                self.in_block = True
                continue

            out.append(self.buf[:marker])
            self.buf = self.buf[marker + 1:]
            self.in_inline = True

        return "".join(out)

    def flush(self) -> str:
        if not self.buf:
            return ""

        if self.in_block:
            rendered = self._render_block(self.buf)
        elif self.in_inline:
            rendered = self._render_inline(self.buf)
        else:
            rendered = self.buf

        self.buf = ""
        self.in_block = False
        self.in_inline = False
        return rendered.replace("`", "")


DEFAULT_PAYLOAD_KW = {
    "model": os.environ.get("LLMSH_MODEL", "ignored"),
    "max_tokens": int(os.environ.get("LLMSH_MAX_TOKENS", 1024)),
    "temperature": float(os.environ.get("LLMSH_TEMPERATURE", 0.7)),
    "repeat_penalty": float(os.environ.get("LLMSH_REPEAT_PENALTY", 1.1)),
    "stream": True,
}


def usage_exit(code: int = 1) -> None:
    prog = os.path.basename(sys.argv[0])
    print(f"Usage:\n  {prog} [-n|--new] <message...>", file=sys.stderr)
    sys.exit(code)


def load_session() -> list:
    try:
        with open(SESSION_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and all(isinstance(m, dict) for m in data):
            return data
    except FileNotFoundError:
        pass
    except Exception:
        # corrupt session file, ignore and start fresh
        pass
    return []


def save_session(messages: list) -> None:
    # write atomically (avoid partial files if interrupted)
    tmp_path = SESSION_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, SESSION_FILE)


def parse_args(argv: list[str]) -> tuple[bool, str]:
    if len(argv) < 2:
        usage_exit(1)

    new = False
    idx = 1
    if argv[1] in ("-n", "--new"):
        new = True
        idx = 2

    if idx >= len(argv):
        usage_exit(1)

    prompt = " ".join(argv[idx:]).strip()
    if not prompt:
        usage_exit(1)

    return new, prompt


def stream_chat(messages: list) -> str:
    payload = dict(DEFAULT_PAYLOAD_KW)
    payload["messages"] = messages
    highlighter = StreamingHighlighter()

    # NOTE: stream=True here is for HTTP streaming; payload["stream"]=True is SSE tokens.
    with requests.post(URL, json=payload, stream=True, timeout=(5, 300)) as r:
        r.raise_for_status()

        assistant_text_parts: list[str] = []

        for raw_line in r.iter_lines(decode_unicode=False):
            if not raw_line:
                continue

            line = raw_line.decode("utf-8", errors="replace")

            # expect SSE lines like: "data: {...}" or "data: [DONE]"
            if not line.startswith("data:"):
                continue

            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break

            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                # ignore malformed chunk
                continue

            # match OpenAI-style streaming schema: choices[0].delta.content
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            token = delta.get("content")
            if token:
                chunk = highlighter.feed(token)
                if chunk:
                    print(chunk, end="", flush=True)
                    assistant_text_parts.append(chunk)

        tail = highlighter.flush()
        if tail:
            print(tail, end="")
            assistant_text_parts.append(tail)

        print("")  # newline after completion
        return "".join(assistant_text_parts)


def main() -> int:
    new, prompt = parse_args(sys.argv)

    if new:
        messages = [SYSTEM_MESSAGE]
    else:
        messages = load_session()
        if not messages:
            messages = [SYSTEM_MESSAGE]

    messages.append({"role": "user", "content": prompt})

    try:
        assistant_text = stream_chat(messages)
    except requests.RequestException as e:
        print(f"[llamash] request failed: {e}", file=sys.stderr)
        return 2

    if assistant_text:
        messages.append({"role": "assistant", "content": assistant_text})

    save_session(messages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
