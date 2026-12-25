#!/usr/bin/env python3
"""Interactive CDB streaming CLI chat and lightweight HTTP/SSE server.

Wraps ``ContinuousDepthBatcher`` (``halting_probe="coda"``, ``RecycledFinalStateCache``)
to stream generated tokens alongside their live exit depth ``r_t`` and running ``mean_depth``.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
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


def create_http_server(
    engine: CDBStreamingEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    default_max_new_tokens: int = 256,
    default_temperature: float = 0.7,
    default_top_p: float = 0.9,
) -> ThreadingHTTPServer:
    """Create a stdlib ``ThreadingHTTPServer`` exposing ``GET /health`` and ``POST /v1/chat/completions``."""
    lock = threading.Lock()

    class _ChatHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "halting_probe": engine.halting_probe,
                        "kv_cache_mode": engine.kv_cache_mode,
                        "tau": engine.tau,
                        "r_min": engine.r_min,
                        "r_max": engine.r_max,
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len)
                payload = json.loads(raw_body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                return

            if not isinstance(payload, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": "'messages' must be a non-empty list"})
                return

            try:
                max_tokens = int(payload.get("max_tokens", payload.get("max_new_tokens", default_max_new_tokens)))
                temperature = float(payload.get("temperature", default_temperature))
                top_p = float(payload.get("top_p", default_top_p))
                tau = float(payload["tau"]) if "tau" in payload and payload["tau"] is not None else None
                r_max = int(payload["r_max"]) if "r_max" in payload and payload["r_max"] is not None else None
                seed = int(payload["seed"]) if "seed" in payload and payload["seed"] is not None else None
                stream = bool(payload.get("stream", True))
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid parameter value: {exc}"})
                return

            if not stream:
                with lock:
                    chunks = list(
                        engine.stream_chat(
                            messages,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            tau=tau,
                            r_max=r_max,
                            seed=seed,
                        )
                    )
                    stats = engine.last_stats
                assert stats is not None
                full_text = "".join(c.text for c in chunks)
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-cdb-{int(time.time() * 1000)}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": full_text},
                                "finish_reason": stats.finish_reason,
                            }
                        ],
                        "tokens": [c.token_id for c in chunks],
                        "depths": [c.exit_depth for c in chunks],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                        },
                        "depth_stats": {
                            "mean_depth": stats.mean_depth,
                            "min_depth": stats.min_depth,
                            "max_depth": stats.max_depth,
                            "tok_s": stats.tok_s,
                            "elapsed_s": stats.elapsed_s,
                        },
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            with lock:
                depth_sum = 0
                count = 0
                for chunk in engine.stream_chat(
                    messages,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    tau=tau,
                    r_max=r_max,
                    seed=seed,
                ):
                    count += 1
                    depth_sum += chunk.exit_depth
                    event = {
                        "token": chunk.text,
                        "token_id": chunk.token_id,
                        "depth": chunk.exit_depth,
                        "mean_depth": round(depth_sum / count, 4),
                    }
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                stats = engine.last_stats

            assert stats is not None
            final_event = {
                "done": True,
                "finish_reason": stats.finish_reason,
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                },
                "depth_stats": {
                    "mean_depth": stats.mean_depth,
                    "min_depth": stats.min_depth,
                    "max_depth": stats.max_depth,
                    "tok_s": stats.tok_s,
                    "elapsed_s": stats.elapsed_s,
                },
            }
            self.wfile.write(f"data: {json.dumps(final_event)}\n\n".encode("utf-8"))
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
) -> None:
    server = create_http_server(
        engine,
        host=host,
        port=port,
        default_max_new_tokens=default_max_new_tokens,
        default_temperature=default_temperature,
        default_top_p=default_top_p,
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
