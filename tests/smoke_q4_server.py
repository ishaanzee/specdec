#!/usr/bin/env python3
"""Smoke test of a running Qwen4 server (scripts/q4_serve.sh), real model.

    .venv/bin/python tests/smoke_q4_server.py [--url http://127.0.0.1:8082]

Checks the OpenAI endpoints (chat, streaming, a tool call), the prompt cache
(next turn, an identical resend, a new conversation with the same system prompt
after an unrelated small request) and the Ollama endpoints.
"""
import argparse
import json
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8082")
URL = ap.parse_args().url


def post(path, body, stream=False):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = urllib.request.urlopen(req)
    return r if stream else json.load(r)


def get(path):
    return json.load(urllib.request.urlopen(URL + path))


def chat(messages, **kw):
    r = post("/v1/chat/completions", {"model": "qwen4", "messages": messages, "max_tokens": 64, **kw})
    return r["choices"][0], r["timings"]


assert get("/health")["status"] == "ok"
assert get("/v1/models")["data"][0]["id"]

# chat + cache on the next turn and on a resend
SYSTEM = "You are a terse assistant. " + "Keep every answer under twenty words. " * 40
m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Name the capital of France."}]
c, t = chat(m)
assert "Paris" in c["message"]["content"], c
n1 = t["prompt_n"] + t["cache_n"]
m2 = m + [{"role": "assistant", "content": c["message"]["content"]}, {"role": "user", "content": "And of Italy?"}]
c2, t2 = chat(m2)
assert "Rome" in c2["message"]["content"], c2
assert t2["cache_n"] >= n1 - 8, ("next turn should reuse the previous prompt", t2)
c3, t3 = chat(m2)
assert t3["prompt_n"] == 0, ("identical resend should need no prefill", t3)

# an unrelated small request, then a new conversation with the same system prompt
chat([{"role": "user", "content": "Give a two-word title for a chat about Paris."}], max_tokens=8)
c4, t4 = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Name the capital of Japan."}])
assert "Tokyo" in c4["message"]["content"], c4
assert t4["cache_n"] > 200, ("the system prompt should come from the cache", t4)

# streaming
text, done = "", False
for line in post("/v1/chat/completions", {"model": "qwen4", "stream": True, "max_tokens": 32,
                                          "messages": [{"role": "user", "content": "Count from 1 to 5."}]}, stream=True):
    line = line.decode().strip()
    if line == "data: [DONE]":
        done = True
    elif line.startswith("data: "):
        d = json.loads(line[6:])
        if d.get("choices"):
            text += d["choices"][0]["delta"].get("content") or ""
assert done and "3" in text, text

# tool call
tools = [{"type": "function", "function": {"name": "read", "description": "Read a file from disk",
                                           "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}},
                                                          "required": ["filePath"]}}}]
c, _ = chat([{"role": "user", "content": "Show me what is in src/main.py."}], tools=tools, max_tokens=120)
call = c["message"]["tool_calls"][0]["function"]
assert c["finish_reason"] == "tool_calls" and call["name"] == "read", c
assert json.loads(call["arguments"]) == {"filePath": "src/main.py"}, call

# Ollama
assert get("/api/version")["version"]
assert get("/api/tags")["models"][0]["name"] == "qwen4"
assert "tools" in post("/api/show", {"model": "qwen4"})["capabilities"]
r = post("/api/chat", {"model": "qwen4", "stream": False, "options": {"num_predict": 20},
                       "messages": [{"role": "user", "content": "Reply with the single word: pong"}]})
assert r["done"] and "pong" in r["message"]["content"].lower(), r
lines = [json.loads(l) for l in post("/api/chat", {"model": "qwen4", "options": {"num_predict": 20},
                                                   "messages": [{"role": "user", "content": "Count from 1 to 3."}]},
                                     stream=True)]
assert lines[-1]["done"] and lines[-1]["eval_count"] > 0 and "2" in "".join(l["message"]["content"] for l in lines)
r = post("/api/generate", {"model": "qwen4", "prompt": "2+2= (one number)", "stream": False, "options": {"num_predict": 8}})
assert "4" in r["response"], r
r = post("/api/chat", {"model": "qwen4", "stream": False, "tools": tools, "options": {"num_predict": 120},
                       "messages": [{"role": "user", "content": "Show me what is in src/main.py."}]})
assert r["message"]["tool_calls"][0]["function"] == {"name": "read", "arguments": {"filePath": "src/main.py"}}, r
print("ok:", f"next turn cached {t2['cache_n']}/{t2['cache_n'] + t2['prompt_n']},",
      f"new conversation cached {t4['cache_n']}/{t4['cache_n'] + t4['prompt_n']},",
      f"generation {t['predicted_per_second']:.0f} tok/s")
