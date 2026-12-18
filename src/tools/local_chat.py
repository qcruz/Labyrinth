"""Bounded, loopback-only Ollama chat for the sandbox."""
import http.client
import json

MODEL = "llama3.1"
MAX_PROMPT = 512
MAX_REPLY = 1024
MAX_BODY = 16384


def reply(history, prompt, timeout=10):
    messages = [*history[-2:], {"role": "user", "content": prompt[:MAX_PROMPT]}]
    body = json.dumps(dict(model=MODEL, messages=messages, stream=False,
                           options=dict(num_predict=64, num_ctx=2048)))
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        conn.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            return ("model_missing" if res.status == 404 else f"http_{res.status}"), ""
        raw = res.read(MAX_BODY + 1)
        if len(raw) > MAX_BODY:
            return "oversize", ""
        data = json.loads(raw)
        msg = data["message"]
        text = msg["content"]
        if msg.get("role") != "assistant" or not isinstance(text, str) or not text.strip():
            return "invalid_reply", ""
        return "ok", text[:MAX_REPLY]
    except TimeoutError:
        return "timeout", ""
    except (OSError, http.client.HTTPException):
        return "unavailable", ""
    except (ValueError, KeyError, TypeError, RecursionError):
        return "invalid_reply", ""
    finally:
        conn.close()
