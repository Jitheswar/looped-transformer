#!/usr/bin/env python3
"""Interactive CDB streaming CLI chat and lightweight HTTP/SSE server.

Wraps ``ContinuousDepthBatcher`` (``halting_probe="coda"``, ``RecycledFinalStateCache``)
to stream generated tokens alongside their live exit depth ``r_t`` and running ``mean_depth``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from looped_tf.serving import CDBStreamingEngine

# ANSI color codes for live depth visualization.
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_DIM = "\033[2m"
_RESET = "\033[0m"


def _depth_color(depth: int) -> str:
    if depth <= 4:
        return _GREEN
    if depth <= 16:
        return _YELLOW
    return _RED


def format_depth_token(
    text: str,
    depth: int,
    mean_depth: float,
    *,
    show_depth: bool,
    use_color: bool = True,
) -> str:
    """Format a streamed token with optional color-coded exit depth telemetry."""
    if not show_depth:
        return text
    if use_color:
        color = _depth_color(depth)
        return f"{color}{text}{_RESET}{_DIM}[r={depth}|μ={mean_depth:.1f}]{_RESET}"
    return f"{text}[r={depth}|μ={mean_depth:.1f}]"


def _format_turn_summary(engine: CDBStreamingEngine) -> str:
    stats = engine.last_stats
    if stats is None:
        return "[no stats]"
    return (
        f"[tokens={stats.completion_tokens}, tok/s={stats.tok_s:.1f}, "
        f"mean_depth={stats.mean_depth:.2f}, min/max_depth={stats.min_depth}/{stats.max_depth}, "
        f"finish={stats.finish_reason}]"
    )


def run_cli(
    engine: CDBStreamingEngine,
    *,
    system_prompt: str | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    show_depth: bool = False,
    seed: int | None = None,
) -> None:
    """Run an interactive multi-turn terminal chat loop with live depth streaming."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    use_color = sys.stdout.isatty()
    print(
        f"Looped-TF CDB Chat | probe={engine.halting_probe} | cache={engine.kv_cache_mode} | "
        f"tau={engine.tau:g} | r=[{engine.r_min},{engine.r_max}] | show_depth={show_depth}"
    )
    print("Commands: /reset, /stats, /quit")

    while True:
        try:
            user_text = input("\nuser> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        stripped = user_text.strip()
        if not stripped:
            continue
        if stripped in {"/quit", "/exit"}:
            break
        if stripped == "/reset":
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            print("[conversation reset]")
            continue
        if stripped == "/stats":
            print(_format_turn_summary(engine))
            continue

        messages.append({"role": "user", "content": user_text})
        print("assistant> ", end="", flush=True)

        reply_parts: list[str] = []
        depth_sum = 0
        count = 0
        for chunk in engine.stream_chat(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        ):
            count += 1
            depth_sum += chunk.exit_depth
            running_mean = depth_sum / count
            if chunk.text:
                reply_parts.append(chunk.text)
            rendered = format_depth_token(
                chunk.text,
                chunk.exit_depth,
                running_mean,
                show_depth=show_depth,
                use_color=use_color,
            )
            print(rendered, end="", flush=True)

        print()
        print(_format_turn_summary(engine))
        messages.append({"role": "assistant", "content": "".join(reply_parts)})


class RequestError(ValueError):
    """Client error that maps to an HTTP 4xx JSON response."""

    def __init__(self, message: str, status: int = 400, code: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status = status
        self.code = code


_VALID_ROLES = ("system", "user", "assistant")
MAX_BODY_BYTES = 1 << 20  # 1 MiB request body cap.
MAX_MESSAGES = 256
MAX_TAU = 10.0
MAX_TEMPERATURE = 5.0


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _opt_int(payload: dict[str, Any], key: str, lo: int, hi: int) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    if not _is_int(value):
        raise RequestError(f"'{key}' must be an integer, got {type(value).__name__}")
    if not lo <= value <= hi:
        raise RequestError(f"'{key}' must be in [{lo}, {hi}], got {value}")
    return int(value)


def _opt_float(payload: dict[str, Any], key: str, lo: float, hi: float) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    if not _is_number(value):
        raise RequestError(f"'{key}' must be a finite number")
    if not lo <= value <= hi:
        raise RequestError(f"'{key}' must be in [{lo:g}, {hi:g}], got {value}")
    return float(value)


def parse_chat_request(
    payload: Any,
    *,
    engine: CDBStreamingEngine,
    default_max_new_tokens: int,
    default_temperature: float,
    default_top_p: float,
    max_tokens_limit: int,
) -> dict[str, Any]:
    """Validate an OpenAI-style chat payload; raise ``RequestError`` (HTTP 400) on any problem."""
    if not isinstance(payload, dict):
        raise RequestError("JSON body must be an object")

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("'messages' must be a non-empty list")
    if len(messages) > MAX_MESSAGES:
        raise RequestError(f"'messages' may contain at most {MAX_MESSAGES} entries")
    clean_messages: list[dict[str, str]] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise RequestError(f"messages[{i}] must be an object")
        role = msg.get("role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            raise RequestError(f"messages[{i}].role must be one of {list(_VALID_ROLES)}")
        content = msg.get("content")
        if not isinstance(content, str):
            raise RequestError(f"messages[{i}].content must be a string")
        entry = {"role": role, "content": content}
        thinking = msg.get("thinking")
        if thinking is not None:
            if not isinstance(thinking, str) or role != "assistant":
                raise RequestError(f"messages[{i}].thinking must be a string on assistant messages")
            entry["thinking"] = thinking
        clean_messages.append(entry)

    if "max_tokens" in payload and payload["max_tokens"] is not None:
        max_tokens = _opt_int(payload, "max_tokens", 1, max_tokens_limit)
    else:
        max_tokens = _opt_int(payload, "max_new_tokens", 1, max_tokens_limit)
    if max_tokens is None:
        max_tokens = min(int(default_max_new_tokens), max_tokens_limit)

    temperature = _opt_float(payload, "temperature", 0.0, MAX_TEMPERATURE)
    top_p = _opt_float(payload, "top_p", 0.0, 1.0)
    tau = _opt_float(payload, "tau", 0.0, MAX_TAU)
    r_max = _opt_int(payload, "r_max", engine.r_min, engine.r_max)
    seed = _opt_int(payload, "seed", -(2**63), 2**63 - 1)

    stream = payload.get("stream", False)
    if stream is None:
        stream = False
    if not isinstance(stream, bool):
        raise RequestError("'stream' must be a boolean")

    return {
        "messages": clean_messages,
        "max_tokens": max_tokens,
        "temperature": default_temperature if temperature is None else temperature,
        "top_p": default_top_p if top_p is None else top_p,
        "tau": tau,
        "r_max": r_max,
        "seed": seed,
        "stream": stream,
    }


def _usage(stats: Any) -> dict[str, int]:
    return {
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.completion_tokens,
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
    }


def _depth_stats(stats: Any) -> dict[str, Any]:
    return {
        "mean_depth": stats.mean_depth,
        "min_depth": stats.min_depth,
        "max_depth": stats.max_depth,
        "tok_s": stats.tok_s,
        "elapsed_s": stats.elapsed_s,
    }


def _openai_finish_reason(reason: str) -> str:
    return reason if reason in ("stop", "length") else "length"


def create_http_server(
    engine: CDBStreamingEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    default_max_new_tokens: int = 256,
    default_temperature: float = 0.7,
    default_top_p: float = 0.9,
    max_tokens_limit: int | None = None,
    max_queue: int = 4,
    queue_timeout_s: float = 30.0,
    request_timeout_s: float = 120.0,
    socket_timeout_s: float = 30.0,
    model_name: str = "looped-tf-cdb",
) -> ThreadingHTTPServer:
    """Create a stdlib ``ThreadingHTTPServer`` exposing ``GET /health`` and ``POST /v1/chat/completions``.

    Generation is serialized on one engine. At most ``max_queue`` requests may wait for it, each
    for at most ``queue_timeout_s`` (HTTP 429 when the queue is full, 503 on wait timeout), and a
    running request is cut off after ``request_timeout_s``. ``/health`` never takes the lock.
    """
    if not _is_int(default_max_new_tokens) or default_max_new_tokens < 1:
        raise ValueError(
            f"default_max_new_tokens must be an integer >= 1, got {default_max_new_tokens!r}"
        )
    if not _is_number(default_temperature) or not (0.0 <= default_temperature <= MAX_TEMPERATURE):
        raise ValueError(
            f"default_temperature must be a finite number in [0, {MAX_TEMPERATURE:g}], got {default_temperature!r}"
        )
    if not _is_number(default_top_p) or not (0.0 <= default_top_p <= 1.0):
        raise ValueError(
            f"default_top_p must be a finite number in [0, 1], got {default_top_p!r}"
        )
    if max_tokens_limit is not None:
        if not _is_int(max_tokens_limit) or max_tokens_limit < 1:
            raise ValueError(f"max_tokens_limit must be an integer >= 1, got {max_tokens_limit!r}")
        token_limit = int(max_tokens_limit)
    else:
        token_limit = int(engine.model.config.max_seq_len)
    if not _is_int(max_queue) or max_queue < 0:
        raise ValueError(f"max_queue must be an integer >= 0, got {max_queue!r}")
    if not _is_number(queue_timeout_s) or queue_timeout_s < 0:
        raise ValueError(f"queue_timeout_s must be a finite number >= 0, got {queue_timeout_s!r}")
    if not _is_number(request_timeout_s) or request_timeout_s < 0:
        raise ValueError(f"request_timeout_s must be a finite number >= 0, got {request_timeout_s!r}")
    if not _is_number(socket_timeout_s) or socket_timeout_s <= 0:
        raise ValueError(f"socket_timeout_s must be a finite number > 0, got {socket_timeout_s!r}")
    queue_timeout = float(queue_timeout_s)
    gen_lock = threading.Lock()
    state_lock = threading.Lock()
    waiting = 0

    def acquire_slot() -> str:
        nonlocal waiting
        with state_lock:
            if gen_lock.acquire(blocking=False):
                return "ok"
            if waiting >= max_queue:
                return "full"
            waiting += 1
        got = gen_lock.acquire(timeout=queue_timeout)
        with state_lock:
            waiting -= 1
        return "ok" if got else "timeout"

    class _DeadlineRaw(io.RawIOBase):
        """Raw stream wrapper enforcing a shared monotonic deadline on header reads."""

        def __init__(self, raw: Any, conn: Any) -> None:
            self._raw = raw
            self._conn = conn
            self.deadline: float | None = None

        def readable(self) -> bool:
            return True

        def readinto(self, b: Any) -> int:
            if self.deadline is not None:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("Timed out reading HTTP request headers")
                self._conn.settimeout(remaining)
            return int(self._raw.readinto(b))

        def close(self) -> None:
            try:
                self._raw.close()
            finally:
                super().close()

    class _ChatHandler(BaseHTTPRequestHandler):
        timeout = socket_timeout_s

        def setup(self) -> None:
            super().setup()
            self._rfile_raw = _DeadlineRaw(self.rfile.detach(), self.connection)
            self.rfile = io.BufferedReader(self._rfile_raw)

        def handle_one_request(self) -> None:
            self._rfile_raw.deadline = time.monotonic() + float(socket_timeout_s)
            try:
                super().handle_one_request()
            finally:
                self._rfile_raw.deadline = None

        def parse_request(self) -> bool:
            try:
                return super().parse_request()
            finally:
                self._rfile_raw.deadline = None
                try:
                    self.connection.settimeout(float(socket_timeout_s))
                except OSError:
                    pass

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _send_error_json(self, status: int, message: str, code: str = "invalid_request_error") -> None:
            self._send_json(status, {"error": {"message": message, "type": code, "code": status}})

        def send_error(  # type: ignore[override]
            self, code: int, message: str | None = None, explain: str | None = None
        ) -> None:
            del explain
            try:
                self._send_error_json(code, message or self.responses.get(code, ("error",))[0])
            except OSError:
                self.close_connection = True

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0].rstrip("/") == "/health":
                with state_lock:
                    queued = waiting
                try:
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "halting_probe": engine.halting_probe,
                            "kv_cache_mode": engine.kv_cache_mode,
                            "tau": engine.tau,
                            "r_min": engine.r_min,
                            "r_max": engine.r_max,
                            "busy": gen_lock.locked(),
                            "queued": queued,
                            "max_queue": max_queue,
                        },
                    )
                except OSError:
                    self.close_connection = True
                return
            try:
                self._send_error_json(404, f"Unknown path: {self.path}", "not_found")
            except OSError:
                self.close_connection = True

        def _read_json_body(self) -> Any:
            te_headers = self.headers.get_all("Transfer-Encoding") or []
            if te_headers:
                raise RequestError("Transfer-Encoding is not supported; send Content-Length")
            cl_headers = self.headers.get_all("Content-Length") or []
            if not cl_headers:
                raise RequestError("Content-Length header is required")
            if len(cl_headers) > 1:
                raise RequestError("Duplicate Content-Length headers are not allowed")
            raw_len = cl_headers[0]
            stripped_len = raw_len.strip(" \t")
            if not stripped_len or not stripped_len.isascii() or not stripped_len.isdigit():
                raise RequestError(f"Invalid Content-Length: {raw_len!r}")
            if len(stripped_len) > 18:
                if len(stripped_len.lstrip("0")) > 18:
                    raise RequestError(
                        f"Request body too large (> {MAX_BODY_BYTES} bytes)",
                        status=413,
                    )
                raise RequestError("Invalid Content-Length")
            content_len = int(stripped_len)
            if content_len > MAX_BODY_BYTES:
                raise RequestError(
                    f"Request body too large ({content_len} > {MAX_BODY_BYTES} bytes)",
                    status=413,
                )
            body_chunks: list[bytes] = []
            remaining = content_len
            read_deadline = time.monotonic() + float(socket_timeout_s)
            orig_timeout = self.connection.gettimeout()
            try:
                while remaining > 0:
                    time_left = read_deadline - time.monotonic()
                    if time_left <= 0.0:
                        raise RequestError("Timed out reading request body", status=408)
                    self.connection.settimeout(time_left)
                    chunk = self.rfile.read1(min(remaining, 65536))
                    if not chunk:
                        break
                    body_chunks.append(chunk)
                    remaining -= len(chunk)
            except RequestError:
                raise
            except (TimeoutError, OSError) as exc:
                raise RequestError(f"Could not read request body: {exc}", status=408) from None
            finally:
                try:
                    self.connection.settimeout(orig_timeout)
                except OSError:
                    pass
            raw_body = b"".join(body_chunks)
            if len(raw_body) != content_len:
                raise RequestError("Request body shorter than Content-Length")
            try:
                return json.loads(raw_body.decode("utf-8"))
            except (ValueError, RecursionError) as exc:  # includes UnicodeDecodeError/JSONDecodeError
                raise RequestError(f"Invalid JSON payload: {exc}") from None

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0].rstrip("/") != "/v1/chat/completions":
                try:
                    self._send_error_json(404, f"Unknown path: {self.path}", "not_found")
                except OSError:
                    self.close_connection = True
                return
            self._started = False
            try:
                payload = self._read_json_body()
                req = parse_chat_request(
                    payload,
                    engine=engine,
                    default_max_new_tokens=default_max_new_tokens,
                    default_temperature=default_temperature,
                    default_top_p=default_top_p,
                    max_tokens_limit=token_limit,
                )
                slot = acquire_slot()
                if slot == "full":
                    self._send_error_json(429, "Server busy: request queue is full", "rate_limit_error")
                    return
                if slot == "timeout":
                    self._send_error_json(
                        503, "Server busy: timed out waiting for the generation slot", "server_busy"
                    )
                    return
                try:
                    self._generate(req)
                finally:
                    gen_lock.release()
            except RequestError as exc:
                if not self._started:
                    try:
                        self._send_error_json(exc.status, str(exc), exc.code)
                    except OSError:
                        self.close_connection = True
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True
            except Exception as exc:  # noqa: BLE001 - never drop the connection silently
                if not self._started:
                    try:
                        self._send_error_json(500, f"Internal error: {type(exc).__name__}: {exc}", "server_error")
                    except OSError:
                        self.close_connection = True
                else:
                    self.close_connection = True

        def _generate(self, req: dict[str, Any]) -> None:
            """Run generation (lock held) and write the response."""
            created = int(time.time())
            cmpl_id = f"chatcmpl-cdb-{uuid.uuid4().hex[:24]}"
            deadline = time.perf_counter() + request_timeout_s
            gen = engine.stream_chat(
                req["messages"],
                max_new_tokens=req["max_tokens"],
                temperature=req["temperature"],
                top_p=req["top_p"],
                tau=req["tau"],
                r_max=req["r_max"],
                seed=req["seed"],
                deadline=deadline,
            )

            if not req["stream"]:
                try:
                    try:
                        chunks = list(gen)
                    except ValueError as exc:
                        raise RequestError(str(exc)) from None
                finally:
                    gen.close()
                stats = engine.last_stats
                assert stats is not None
                full_text = "".join(c.text for c in chunks)
                self._send_json(
                    200,
                    {
                        "id": cmpl_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": full_text},
                                "finish_reason": _openai_finish_reason(stats.finish_reason),
                            }
                        ],
                        "tokens": [c.token_id for c in chunks],
                        "depths": [c.exit_depth for c in chunks],
                        "usage": _usage(stats),
                        "depth_stats": {**_depth_stats(stats), "timed_out": stats.finish_reason == "timeout"},
                    },
                )
                return

            def frame(delta: dict[str, Any], finish: str | None, **extra: Any) -> bytes:
                event = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    **extra,
                }
                return f"data: {json.dumps(event)}\n\n".encode("utf-8")

            # Pull the first chunk before committing to a 200 so engine-side ValueErrors can still be a 400.
            it = iter(gen)
            try:
                try:
                    first = next(it, None)
                except ValueError as exc:
                    raise RequestError(str(exc)) from None

                self._started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(frame({"role": "assistant", "content": ""}, None))

                depth_sum = 0
                count = 0
                chunk = first
                while chunk is not None:
                    count += 1
                    depth_sum += chunk.exit_depth
                    if chunk.text:
                        self.wfile.write(
                            frame(
                                {"content": chunk.text},
                                None,
                                cdb={
                                    "token_id": chunk.token_id,
                                    "depth": chunk.exit_depth,
                                    "mean_depth": round(depth_sum / count, 4),
                                },
                            )
                        )
                        self.wfile.flush()
                    chunk = next(it, None)
            finally:
                gen.close()

            stats = engine.last_stats
            assert stats is not None
            self.wfile.write(
                frame(
                    {},
                    _openai_finish_reason(stats.finish_reason),
                    usage=_usage(stats),
                    depth_stats={**_depth_stats(stats), "timed_out": stats.finish_reason == "timeout"},
                )
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return ThreadingHTTPServer((host, int(port)), _ChatHandler)


def run_http_server(
    engine: CDBStreamingEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    default_max_new_tokens: int = 256,
    default_temperature: float = 0.7,
    default_top_p: float = 0.9,
    **server_kwargs: Any,
) -> None:
    server = create_http_server(
        engine,
        host=host,
        port=port,
        default_max_new_tokens=default_max_new_tokens,
        default_temperature=default_temperature,
        default_top_p=default_top_p,
        **server_kwargs,
    )
    print(
        f"Serving CDB HTTP/SSE on http://{host}:{server.server_address[1]} "
        f"(POST /v1/chat/completions, GET /health) | "
        f"probe={engine.halting_probe} | tau={engine.tau:g} | r_max={engine.r_max}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live adaptive-depth CDB streaming chat & HTTP/SSE server.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint dir or model.safetensors path.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer spec (auto-detected if omitted).")
    parser.add_argument("--mode", type=str, default="cli", choices=["cli", "http"])
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tau", type=float, default=5.0e-4)
    parser.add_argument("--r-min", type=int, default=1)
    parser.add_argument("--r-max", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-tokens-limit", type=int, default=None, help="Per-request max_tokens cap (default: model max_seq_len).")
    parser.add_argument("--max-queue", type=int, default=4, help="Max requests waiting for the generation slot (429 beyond).")
    parser.add_argument("--queue-timeout", type=float, default=30.0, help="Seconds a request may wait for the slot (503 after).")
    parser.add_argument("--request-timeout", type=float, default=120.0, help="Seconds a running request may generate before being cut off.")
    parser.add_argument("--system", type=str, default=None)
    parser.add_argument("--show-depth", action="store_true")
    parser.add_argument("--dtype", type=str, default=None, choices=["float32", "bfloat16"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    engine = CDBStreamingEngine.from_checkpoint(
        checkpoint=args.checkpoint,
        tokenizer_spec=args.tokenizer,
        device=args.device,
        dtype=args.dtype,
        tau=args.tau,
        r_min=args.r_min,
        r_max=args.r_max,
        kv_cache_mode="recycled",
        halting_probe="coda",
    )

    if args.mode == "http":
        run_http_server(
            engine,
            host=args.host,
            port=args.port,
            default_max_new_tokens=args.max_new_tokens,
            default_temperature=args.temperature,
            default_top_p=args.top_p,
            max_tokens_limit=args.max_tokens_limit,
            max_queue=args.max_queue,
            queue_timeout_s=args.queue_timeout,
            request_timeout_s=args.request_timeout,
        )
    else:
        run_cli(
            engine,
            system_prompt=args.system,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            show_depth=args.show_depth,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
