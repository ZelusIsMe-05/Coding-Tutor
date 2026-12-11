#!/usr/bin/env python3
"""A fake OpenAI-compatible server, for testing the pipeline on a machine without a GPU.

It answers /v1/chat/completions with canned text instead of running a model:
- the tutor and the student say a short placeholder sentence;
- the moderator ends the dialogue after a few rounds;
- in the post-test, the "student" returns the reference solution for some samples
  and a wrong body for the others, so that both Pass and Fail results appear.

The dialogues it produces are meaningless; it only checks that every script runs and that
the files have the right format. Standard library only.

Usage (from the Coding-Tutor folder):
  python freerun/mock_server.py --prompt_element_file datagen/out/prompt_elements_gen.jsonl --port 8008
  then point the scripts at  --endpoint http://127.0.0.1:8008/v1
"""

import argparse
import hashlib
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"elements": {}, "ignore_n": False}


def _answer(messages):
    text = "\n".join(m.get("content", "") for m in messages)
    first = messages[0].get("content", "") if messages else ""
    if "tutor's goal is completed" in text:  # moderator
        rounds = text.count("[tutor]:") + text.count("[student]:")
        return "yes" if rounds >= 5 else "no"
    if "Completed Code:" in text or "Please directly complete" in text:  # post-test
        m = re.search(r"complete the (\w+) function", text)
        name = m.group(1) if m else ""
        element = STATE["elements"].get(name)
        # the same prompt always gets the same kind of answer, so some dialogues pass and others fail
        if element and int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 2 == 0:
            return "```python\n" + element["reference_code"] + "```"
        return "```python\ndef %s(*args, **kwargs):\n    return None\n```" % (name or "f")
    if first.startswith("You are a college tutor"):
        return "[mock tutor] Let us work on the next step of the function. Does that make sense?"
    return "[mock student] Yes, I think I understand. What should I do next?"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length) or b"{}")
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": "only /v1/chat/completions is mocked"})
            return
        n = 1 if STATE["ignore_n"] else int(req.get("n") or 1)
        choices = [{"index": i, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": _answer(req.get("messages", []))}}
                   for i in range(n)]
        self._send(200, {"id": f"mock-{time.time_ns()}", "object": "chat.completion",
                         "created": int(time.time()), "model": req.get("model", "mock"), "choices": choices,
                         "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt_element_file", required=True)
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--ignore_n", action="store_true", help="return one choice whatever `n` is (like Ollama)")
    args = ap.parse_args()
    with open(args.prompt_element_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                STATE["elements"][d["function_name"]] = d
    STATE["ignore_n"] = args.ignore_n
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock server on http://127.0.0.1:{args.port}/v1  ({len(STATE['elements'])} tasks)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
