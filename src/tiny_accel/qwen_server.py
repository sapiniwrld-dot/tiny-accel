"""OpenAI-compatible chat server for our Qwen3.5 decoder.

    uv run --group qwen python -m tiny_accel.qwen_server

Serves GET /v1/models and POST /v1/chat/completions (plain or streaming).
Text only: no tools, images or thinking. One request runs at a time; others
wait. There is no authentication, so it listens on this machine only unless
--host says otherwise.
"""

import argparse
import json
import select
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .qwen import QwenDecoder

MAX_BODY = 10 * 2**20
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
ROLES = ("system", "user", "assistant")


class RequestError(Exception):
    def __init__(self, message, status=400, code="invalid_request_error"):
        super().__init__(message)
        self.status, self.code = status, code


@dataclass
class Params:
    """Sampling settings. Defaults are the ones shipped with the model."""
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.5
    max_tokens: int | None = None
    seed: int | None = None
    stop: tuple[str, ...] = ()


def _number(body, key, default, low, high):
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not low <= v <= high:
        raise RequestError(f"{key} must be a number from {low} to {high}")
    return v


def _integer(body, key, low):
    v = body.get(key)
    if v is not None and (isinstance(v, bool) or not isinstance(v, int)
                          or v < low):
        raise RequestError(f"{key} must be an integer of at least {low}")
    return v


def parse_params(body: dict) -> Params:
    if body.get("tools") or body.get("functions"):
        raise RequestError("tools are not supported")
    if body.get("reasoning_effort") not in (None, "none"):
        raise RequestError("thinking is not supported; use "
                           'reasoning_effort "none"')
    if (body.get("response_format") or {"type": "text"}) != {"type": "text"}:
        raise RequestError("only plain text output is supported")
    if body.get("n") not in (None, 1):
        raise RequestError("n must be 1")
    stop = body.get("stop") or []
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or not all(
            isinstance(s, str) and s for s in stop):
        raise RequestError("stop must be a string or a list of strings")
    limit = _integer(body, "max_completion_tokens", 1)
    if limit is None:
        limit = _integer(body, "max_tokens", 1)
    return Params(
        temperature=_number(body, "temperature", Params.temperature, 0, 2),
        top_p=_number(body, "top_p", Params.top_p, 0, 1),
        presence_penalty=_number(body, "presence_penalty",
                                 Params.presence_penalty, -2, 2),
        max_tokens=limit, seed=_integer(body, "seed", 0), stop=tuple(stop))


def parse_messages(body: dict) -> list[tuple[str, str]]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    out = []
    for i, m in enumerate(messages):
        role = m.get("role") if isinstance(m, dict) else None
        role = "system" if role == "developer" else role
        if role not in ROLES:
            raise RequestError(f"messages[{i}]: unsupported role")
        if role == "system" and i:
            raise RequestError("a system message must come first")
        content = m.get("content")
        if isinstance(content, list):
            if not all(isinstance(c, dict) and c.get("type") == "text"
                       and isinstance(c.get("text"), str) for c in content):
                raise RequestError(f"messages[{i}]: only text is supported")
            content = "".join(c["text"] for c in content)
        if not isinstance(content, str):
            raise RequestError(f"messages[{i}]: content must be text")
        out.append((role, content.strip()))
    if out[-1][0] != "user":
        raise RequestError("the last message must be from the user")
    return out


def sample(logits: np.ndarray, seen: set, p: Params, rng) -> int:
    logits = logits.astype(np.float64)
    if seen and p.presence_penalty:
        logits[list(seen)] -= p.presence_penalty
    if p.temperature == 0 or p.top_p == 0:
        return int(logits.argmax())
    k = min(p.top_k, logits.size)
    top = np.argpartition(logits, -k)[-k:]
    top = top[np.argsort(-logits[top])]
    probs = np.exp((logits[top] - logits[top[0]]) / p.temperature)
    probs /= probs.sum()
    # Keep the smallest set of tokens that reaches top_p.
    keep = int(np.searchsorted(np.cumsum(probs), p.top_p)) + 1
    probs = probs[:keep] / probs[:keep].sum()
    return int(rng.choice(top[:keep], p=probs))


class Engine:
    """One decoder and its tokenizer, used by one request at a time."""

    def __init__(self, decoder, tokenizer, model: str):
        self.dec, self.tok, self.model = decoder, tokenizer, model
        self.lock = threading.Lock()
        # Text such as "<|im_end|>" in a message must stay plain text; the
        # real markers are added below as ids.
        tokenizer.encode_special_tokens = True
        self.start = tokenizer.token_to_id("<|im_start|>")
        self.end = tokenizer.token_to_id("<|im_end|>")
        self.stops = {self.end, tokenizer.token_to_id("<|endoftext|>")}

    def _encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def prompt_ids(self, messages) -> list[int]:
        ids = []
        for role, content in messages:
            ids += [self.start, *self._encode(f"{role}\n{content}"), self.end,
                    *self._encode("\n")]
        ids += [self.start, *self._encode("assistant\n<think>\n\n</think>"
                                          "\n\n")]
        if len(ids) >= self.dec.context:
            raise RequestError(
                f"the prompt has {len(ids)} tokens; the context window is "
                f"{self.dec.context}", code="context_length_exceeded")
        return ids

    def generate(self, ids, p: Params, result: dict, cancelled=lambda: False):
        """Yield text pieces. Fills result["tokens"] and ["finish_reason"]."""
        from tokenizers.decoders import DecodeStream

        rng = np.random.default_rng(p.seed)
        stream = DecodeStream(skip_special_tokens=True)
        hold = max((len(s) for s in p.stop), default=1) - 1
        seen, text = set(), ""
        result.update(tokens=0, finish_reason="length")
        with self.lock:
            if cancelled():
                return
            self.dec.reset()
            logits = self.dec.prefill(ids)
            while not cancelled():
                t = sample(logits, seen, p, rng)
                if t in self.stops:
                    result["finish_reason"] = "stop"
                    break
                seen.add(t)
                result["tokens"] += 1
                text += stream.step(self.tok, t) or ""
                cuts = [i for i in map(text.find, p.stop) if i >= 0]
                if cuts:
                    text = text[: min(cuts)]
                    result["finish_reason"] = "stop"
                    break
                # Keep back what could be the start of a stop string.
                if len(text) > hold:
                    yield text[: len(text) - hold]
                    text = text[len(text) - hold :]
                if result["tokens"] == p.max_tokens \
                        or self.dec.pos >= self.dec.context:
                    break
                logits = self.dec.step(t)
        if text:
            yield text


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    engine: Engine  # set by make_server
    local_only: bool

    def _json(self, status: int, payload: dict):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _fail(self, e: RequestError):
        self.close_connection = True  # the body may not have been read
        self._json(e.status, {"error": {"message": str(e), "type": e.code,
                                        "code": e.code}})

    def _check_host(self):
        """Stop web pages from reaching a local server by DNS rebinding."""
        host = self.headers.get("Host", "")
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if self.local_only and name.strip("[]").lower() not in LOOPBACK:
            raise RequestError("unexpected Host header", 403)

    def _body(self) -> dict:
        # Browsers can't send this type cross-site without permission.
        if self.headers.get_content_type() != "application/json":
            raise RequestError("Content-Type must be application/json", 415)
        try:
            size = int(self.headers["Content-Length"])
        except (TypeError, ValueError):
            raise RequestError("Content-Length is required", 411) from None
        if not 0 <= size <= MAX_BODY:
            raise RequestError("the request is too large", 413)
        try:
            body = json.loads(self.rfile.read(size))
        except ValueError:
            raise RequestError("the body is not valid JSON") from None
        if not isinstance(body, dict):
            raise RequestError("the body must be a JSON object")
        return body

    def _client_gone(self) -> bool:
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            return bool(ready) and not self.connection.recv(
                1, socket.MSG_PEEK)
        except OSError:
            return True

    def do_GET(self):
        try:
            self._check_host()
            if self.path != "/v1/models":
                raise RequestError("not found", 404)
            self._json(200, {"object": "list", "data": [
                {"id": self.engine.model, "object": "model", "created": 0,
                 "owned_by": "tiny-accel"}]})
        except RequestError as e:
            self._fail(e)

    def do_POST(self):
        try:
            self._check_host()
            if self.path != "/v1/chat/completions":
                raise RequestError("not found", 404)
            body = self._body()
            if body.get("model") != self.engine.model:
                raise RequestError(
                    f"this server only has {self.engine.model}", 404,
                    "model_not_found")
            params = parse_params(body)
            ids = self.engine.prompt_ids(parse_messages(body))
        except RequestError as e:
            self._fail(e)
            return
        base = {"id": f"chatcmpl-{uuid.uuid4().hex}",
                "created": int(time.time()), "model": self.engine.model}
        result = {}
        pieces = self.engine.generate(ids, params, result, self._client_gone)
        try:
            if body.get("stream"):
                options = body.get("stream_options")
                usage = isinstance(options, dict) \
                    and options.get("include_usage")
                self._stream(base, pieces, result, len(ids), usage)
            else:
                text = "".join(pieces)
                self._json(200, base | {
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {
                        "role": "assistant", "content": text},
                        "finish_reason": result["finish_reason"]}],
                    "usage": self._usage(len(ids), result)})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        finally:
            pieces.close()  # releases the decoder if the client left

    @staticmethod
    def _usage(prompt: int, result: dict) -> dict:
        return {"prompt_tokens": prompt,
                "completion_tokens": result["tokens"],
                "total_tokens": prompt + result["tokens"]}

    def _stream(self, base, pieces, result, prompt, usage):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(delta, reason=None):
            event = base | {"object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": delta, "finish_reason": reason}]}
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")

        send({"role": "assistant", "content": ""})
        for piece in pieces:
            send({"content": piece})
        send({}, result["finish_reason"])
        if usage:
            event = base | {"object": "chat.completion.chunk", "choices": [],
                            "usage": self._usage(prompt, result)}
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Server(ThreadingHTTPServer):
    daemon_threads = True


def make_server(engine: Engine, host: str, port: int) -> Server:
    handler = type("BoundHandler", (Handler,), {
        "engine": engine, "local_only": host in LOOPBACK})
    return Server((host, port), handler)


def main(argv=None):
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen3.5:4b")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=11435)
    p.add_argument("--context", type=int, default=8192)
    args = p.parse_args(argv)

    print(f"loading {args.model} ...", flush=True)
    dec, files = QwenDecoder.from_ollama(args.model, args.context)
    tok = Tokenizer.from_file(str(files.path("tokenizer.json")))
    server = make_server(Engine(dec, tok, args.model), args.host, args.port)
    if args.host not in LOOPBACK:
        print("warning: anyone who can reach this address can use the model")
    print(f"ready: http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
