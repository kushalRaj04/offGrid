import json
import os
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from flask_cors import CORS

from services.math_tool import (
    build_math_user_context,
    extract_and_evaluate_prompt,
)
from services.pdf_export import generate_conversation_pdf
from services.pdf_qa import (
    build_rag_user_context,
    chunk_pages,
    extract_pdf_pages,
    rank_chunks,
)
from services.storage import LocalStorage
from services.telemetry import get_system_snapshot
from services.voice import LocalVoiceService

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

LLM_CHAT_URL = os.environ.get(
    "OPENSET_LLM_URL", "http://127.0.0.1:8080/v1/chat/completions"
).strip()
LLM_MODEL = os.environ.get("OPENSET_LLM_MODEL", "openset-llm-2b").strip()
LLM_TIMEOUT_SECONDS = int(os.environ.get("OPENSET_LLM_TIMEOUT", "120"))
DEFAULT_SYSTEM_PROMPT = os.environ.get(
    "OPENSET_SYSTEM_PROMPT",
    "You are a helpful, accurate, and concise AI assistant running locally offline.",
)
ALLOWED_ROLES = {"system", "user", "assistant"}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
MAX_PDF_BYTES = int(os.environ.get("MAX_PDF_UPLOAD_BYTES", str(25 * 1024 * 1024)))
MAX_AUDIO_BYTES = int(os.environ.get("MAX_AUDIO_UPLOAD_BYTES", str(25 * 1024 * 1024)))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = max(MAX_PDF_BYTES, MAX_AUDIO_BYTES) + (1024 * 1024)
CORS(app)


def _validate_local_url(url: str) -> str:
    """Ensure the configured inference endpoint targets a local loopback host."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in LOCAL_HOSTS:
        raise ValueError(
            f"Refusing non-local LLM URL '{url}'. Only localhost/127.0.0.1 endpoints are allowed."
        )
    return f"{parsed.scheme}://{parsed.netloc}"


LLM_BASE_URL = _validate_local_url(LLM_CHAT_URL)
storage = LocalStorage(DATA_DIR / "assistant.db")
voice_service = LocalVoiceService(
    stt_model_dir=Path(
        os.environ.get("LOCAL_STT_MODEL_DIR", str(MODELS_DIR / "stt" / "tiny.en"))
    ),
    tts_model_path=Path(
        os.environ.get(
            "LOCAL_TTS_MODEL_PATH", str(MODELS_DIR / "tts" / "en_US-lessac-medium.onnx")
        )
    ),
)


def _clamp_float(value, default: float, minimum: float, maximum: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, num))


def _clamp_int(value, default: int, minimum: int, maximum: int) -> int:
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, num))


def _normalize_messages(payload: dict) -> list[dict[str, str]]:
    """Validate and normalize chat messages into OpenAI-compatible format."""
    raw_messages = payload.get("messages")
    if raw_messages is None and isinstance(payload.get("message"), str):
        raw_messages = [{"role": "user", "content": payload["message"]}]

    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("Request must include a non-empty 'messages' list.")

    normalized: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            raise ValueError("Each message must be an object with 'role' and 'content'.")
        role = str(item.get("role", "")).strip().lower()
        content = item.get("content")
        if role not in ALLOWED_ROLES:
            raise ValueError(f"Invalid message role: '{role}'.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Each message must contain non-empty string 'content'.")
        normalized.append({"role": role, "content": content})

    system_prompt = payload.get("system_prompt")
    if isinstance(system_prompt, str) and system_prompt.strip():
        has_system = any(msg["role"] == "system" for msg in normalized)
        if not has_system:
            normalized.insert(0, {"role": "system", "content": system_prompt.strip()})
    elif not any(msg["role"] == "system" for msg in normalized) and DEFAULT_SYSTEM_PROMPT:
        normalized.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})

    return normalized


def _extract_error_message(response: requests.Response) -> str:
    """Extract a readable error message from an upstream LLM HTTP response."""
    try:
        data = response.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str):
                return err
            if data.get("message"):
                return str(data["message"])
    except ValueError:
        pass
    text = response.text.strip()
    return text[:300] if text else f"Upstream server returned HTTP {response.status_code}."


def _probe_llm() -> dict[str, Any]:
    """Query local OpenSet LLM status and model metadata."""
    llm_online = False
    llm_status = "offline"
    detected_models: list[str] = []
    model_meta: dict[str, Any] = {}
    detail = None

    try:
        resp = requests.get(f"{LLM_BASE_URL}/v1/models", timeout=3)
        if resp.ok:
            llm_online = True
            llm_status = "online"
            data = resp.json() if resp.content else {}
            for entry in data.get("data", []):
                if isinstance(entry, dict) and entry.get("id"):
                    detected_models.append(str(entry["id"]))
                    if not model_meta and isinstance(entry.get("meta"), dict):
                        model_meta = entry["meta"]
        else:
            health_resp = requests.get(f"{LLM_BASE_URL}/health", timeout=3)
            if health_resp.ok:
                llm_online = True
                llm_status = "online"
            else:
                detail = f"OpenSet LLM returned HTTP {resp.status_code}."
    except requests.ConnectionError:
        detail = f"Cannot connect to OpenSet LLM at {LLM_BASE_URL}."
    except requests.Timeout:
        detail = f"Timed out checking OpenSet LLM at {LLM_BASE_URL}."
    except requests.RequestException as exc:
        detail = f"Error checking OpenSet LLM: {exc}"
    except ValueError:
        llm_online = True
        llm_status = "online"

    return {
        "llm_online": llm_online,
        "llm_status": llm_status,
        "model": detected_models[0] if detected_models else LLM_MODEL,
        "models": detected_models,
        "model_meta": model_meta,
        "detail": detail,
    }


def _retrieve_document_context(
    messages: list[dict[str, str]],
    conversation_id: str | None,
    use_documents: bool,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Attach top matching PDF chunks to the latest user turn so system prefix stays KV-cached."""
    if not use_documents:
        return messages, []

    chunks = storage.get_chunks_for_search(conversation_id)
    if not chunks:
        return messages, []

    last_user_idx = -1
    last_user = ""
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx]["role"] == "user":
            last_user_idx = idx
            last_user = messages[idx]["content"]
            break
    if last_user_idx == -1 or not last_user:
        return messages, []

    ranked = rank_chunks(last_user, chunks, top_k=3)
    if not ranked:
        return messages, []

    augmented = [dict(m) for m in messages]
    augmented[last_user_idx]["content"] = build_rag_user_context(
        ranked, last_user, max_chars=1350
    )

    compact_sources = [
        {
            "document_id": s["document_id"],
            "filename": s["filename"],
            "page_number": s["page_number"],
            "chunk_index": s["chunk_index"],
            "score": s["score"],
            "excerpt": s["excerpt"],
        }
        for s in ranked
    ]
    return augmented, compact_sources


def _augment_with_math_tool(
    messages: list[dict[str, str]],
    use_calculator: bool = True,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Evaluate deterministic math in the latest user turn so local models give exact answers."""
    if not use_calculator:
        return messages, []

    last_user_idx = -1
    last_user = ""
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx]["role"] == "user":
            last_user_idx = idx
            last_user = messages[idx]["content"]
            break
    if last_user_idx == -1 or not last_user:
        return messages, []

    calculations = extract_and_evaluate_prompt(last_user)
    if not calculations:
        return messages, []

    augmented = [dict(m) for m in messages]
    augmented[last_user_idx]["content"] = build_math_user_context(calculations, last_user)
    return augmented, calculations


def _compute_metrics(
    started_at: float,
    first_token_at: float | None,
    usage: dict[str, Any] | None,
    timings: dict[str, Any] | None,
    reply_text: str,
) -> dict[str, Any]:
    total_ms = (time.perf_counter() - started_at) * 1000.0
    ttft_ms = (
        ((first_token_at - started_at) * 1000.0)
        if first_token_at is not None
        else total_ms
    )

    prompt_tokens = None
    completion_tokens = None
    total_tokens = None
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")

    tps = None
    prompt_tps = None
    if isinstance(timings, dict):
        if isinstance(timings.get("predicted_per_second"), (int, float)):
            tps = float(timings["predicted_per_second"])
        if isinstance(timings.get("prompt_per_second"), (int, float)):
            prompt_tps = float(timings["prompt_per_second"])
        if prompt_tokens is None and isinstance(timings.get("prompt_n"), int):
            prompt_tokens = timings["prompt_n"]
        if completion_tokens is None and isinstance(timings.get("predicted_n"), int):
            completion_tokens = timings["predicted_n"]

    if completion_tokens is None and reply_text:
        # Rough fallback estimate (~1.3 tokens per word) when server doesn't emit usage
        completion_tokens = max(1, int(round(len(reply_text.split()) * 1.3)))

    if tps is None and completion_tokens and total_ms > 0:
        gen_ms = max(1.0, total_ms - (ttft_ms if first_token_at else 0.0))
        tps = completion_tokens / (gen_ms / 1000.0)

    return {
        "ttft_ms": round(ttft_ms, 1),
        "total_ms": round(total_ms, 1),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens
        or (
            (prompt_tokens + completion_tokens)
            if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
            else None
        ),
        "tokens_per_sec": round(tps, 2) if tps is not None else None,
        "prompt_per_sec": round(prompt_tps, 2) if prompt_tps is not None else None,
    }


def _sse_event(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"


@app.route("/", methods=["GET"])
def index():
    """Serve the offline chat interface."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    """Check whether the offGrid Flask app, OpenSet-LLM, and local voice/PDF subsystems are ready."""
    probe = _probe_llm()
    return jsonify(
        {
            "app": "offGrid",
            "tagline": "Your AI. Your Machine. Your Rules.",
            "backend": "ok",
            "llm_online": probe["llm_online"],
            "llm_status": probe["llm_status"],
            "llm_url": LLM_CHAT_URL,
            "model": probe["model"],
            "models": probe["models"],
            "model_meta": probe["model_meta"],
            "detail": probe["detail"],
            "voice": voice_service.get_status(),
            "documents": storage.get_document_stats(),
        }
    )


# ---- Chat Endpoints (Preserved + Streaming) ----


@app.route("/api/chat", methods=["POST"])
def chat():
    """Forward conversation history to local OpenSet LLM and return the reply."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON request body.", "code": "invalid_json"}), 400

    conversation_id = payload.get("conversation_id")
    persist = bool(payload.get("persist", False))
    use_documents = bool(payload.get("use_documents", True))
    use_calculator = bool(payload.get("use_calculator", True))
    temperature = _clamp_float(payload.get("temperature"), 0.7, 0.0, 2.0)
    max_tokens = _clamp_int(payload.get("max_tokens"), 1024, 1, 4096)

    if persist:
        if not conversation_id or not storage.get_conversation(conversation_id, include_details=False):
            created = storage.create_conversation(conv_id=conversation_id or None)
            conversation_id = created["id"]
        user_msg_text = payload.get("message")
        if isinstance(user_msg_text, str) and user_msg_text.strip() and not payload.get("retry"):
            storage.add_message(conversation_id, "user", user_msg_text.strip())

    try:
        messages = _normalize_messages(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "invalid_messages"}), 400

    augmented_messages, sources = _retrieve_document_context(
        messages, conversation_id, use_documents
    )
    calculations: list[dict[str, Any]] = []
    if not sources:
        augmented_messages, calculations = _augment_with_math_tool(
            augmented_messages, use_calculator=use_calculator
        )

    upstream_payload = {
        "model": LLM_MODEL,
        "messages": augmented_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    t0 = time.perf_counter()
    try:
        upstream_resp = requests.post(
            LLM_CHAT_URL,
            json=upstream_payload,
            timeout=LLM_TIMEOUT_SECONDS,
        )
    except requests.ConnectionError:
        storage.record_telemetry(
            kind="chat",
            total_ms=(time.perf_counter() - t0) * 1000.0,
            status="error",
            conversation_id=conversation_id,
            model=LLM_MODEL,
            error="llm_unreachable",
        )
        return (
            jsonify(
                {
                    "error": (
                        f"Could not connect to OpenSet LLM at {LLM_CHAT_URL}. "
                        "Make sure OpenSet LLM is running locally (e.g., 'openset-llm serve')."
                    ),
                    "code": "llm_unreachable",
                }
            ),
            503,
        )
    except requests.Timeout:
        storage.record_telemetry(
            kind="chat",
            total_ms=(time.perf_counter() - t0) * 1000.0,
            status="error",
            conversation_id=conversation_id,
            model=LLM_MODEL,
            error="llm_timeout",
        )
        return (
            jsonify(
                {
                    "error": (
                        f"OpenSet LLM timed out after {LLM_TIMEOUT_SECONDS}s. "
                        "Try a shorter prompt or increase OPENSET_LLM_TIMEOUT."
                    ),
                    "code": "llm_timeout",
                }
            ),
            504,
        )
    except requests.RequestException as exc:
        storage.record_telemetry(
            kind="chat",
            total_ms=(time.perf_counter() - t0) * 1000.0,
            status="error",
            conversation_id=conversation_id,
            model=LLM_MODEL,
            error=str(exc)[:160],
        )
        return (
            jsonify(
                {
                    "error": f"Failed to communicate with OpenSet LLM: {exc}",
                    "code": "llm_request_error",
                }
            ),
            502,
        )

    if not upstream_resp.ok:
        err_msg = _extract_error_message(upstream_resp)
        storage.record_telemetry(
            kind="chat",
            total_ms=(time.perf_counter() - t0) * 1000.0,
            status="error",
            conversation_id=conversation_id,
            model=LLM_MODEL,
            error=err_msg[:160],
        )
        return (
            jsonify(
                {
                    "error": err_msg,
                    "code": "llm_http_error",
                    "upstream_status": upstream_resp.status_code,
                }
            ),
            502,
        )

    try:
        data = upstream_resp.json()
    except ValueError:
        return (
            jsonify(
                {
                    "error": "OpenSet LLM returned an invalid JSON response.",
                    "code": "invalid_upstream_json",
                }
            ),
            502,
        )

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return (
            jsonify(
                {
                    "error": "OpenSet LLM returned no completion choices.",
                    "code": "empty_choices",
                }
            ),
            502,
        )

    message_obj = choices[0].get("message") or {}
    reply = message_obj.get("content")
    if not isinstance(reply, str) or not reply.strip():
        return (
            jsonify(
                {
                    "error": "OpenSet LLM returned an empty response.",
                    "code": "empty_reply",
                }
            ),
            502,
        )

    metrics = _compute_metrics(t0, None, data.get("usage"), data.get("timings"), reply)
    if calculations:
        metrics["calculations"] = calculations
    model_used = data.get("model", LLM_MODEL)
    if persist and conversation_id:
        storage.add_message(
            conversation_id,
            "assistant",
            reply,
            sources=sources,
            metrics=metrics,
        )
    storage.record_telemetry(
        kind="chat",
        conversation_id=conversation_id,
        model=model_used,
        prompt_tokens=metrics["prompt_tokens"],
        completion_tokens=metrics["completion_tokens"],
        total_tokens=metrics["total_tokens"],
        ttft_ms=metrics["ttft_ms"],
        total_ms=metrics["total_ms"],
        tokens_per_sec=metrics["tokens_per_sec"],
        prompt_per_sec=metrics["prompt_per_sec"],
        status="ok",
    )

    return jsonify(
        {
            "reply": reply,
            "model": model_used,
            "usage": data.get("usage"),
            "finish_reason": choices[0].get("finish_reason"),
            "sources": sources,
            "calculations": calculations,
            "metrics": metrics,
        }
    )


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    """Stream tokens from local OpenSet LLM via Server-Sent Events and persist messages."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON request body.", "code": "invalid_json"}), 400

    conversation_id = payload.get("conversation_id")
    persist = bool(payload.get("persist", bool(conversation_id)))
    use_documents = bool(payload.get("use_documents", True))
    use_calculator = bool(payload.get("use_calculator", True))
    temperature = _clamp_float(payload.get("temperature"), 0.7, 0.0, 2.0)
    max_tokens = _clamp_int(payload.get("max_tokens"), 1024, 1, 4096)

    # Ensure conversation exists if persistence is requested
    if persist:
        if not conversation_id or not storage.get_conversation(conversation_id, include_details=False):
            created = storage.create_conversation(conv_id=conversation_id or None)
            conversation_id = created["id"]

        user_msg_text = payload.get("message")
        if isinstance(user_msg_text, str) and user_msg_text.strip() and not payload.get("retry"):
            storage.add_message(conversation_id, "user", user_msg_text.strip())

        if not payload.get("messages"):
            conv = storage.get_conversation(conversation_id, include_details=True) or {}
            payload = {
                **payload,
                "messages": [
                    {"role": m["role"], "content": m["content"]}
                    for m in conv.get("messages", [])
                ],
            }

    try:
        messages = _normalize_messages(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "invalid_messages"}), 400

    augmented_messages, sources = _retrieve_document_context(
        messages, conversation_id, use_documents
    )
    calculations: list[dict[str, Any]] = []
    if not sources:
        augmented_messages, calculations = _augment_with_math_tool(
            augmented_messages, use_calculator=use_calculator
        )

    upstream_payload = {
        "model": LLM_MODEL,
        "messages": augmented_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    def generate():
        t0 = time.perf_counter()
        first_token_at: float | None = None
        collected_parts: list[str] = []
        usage: dict[str, Any] | None = None
        timings: dict[str, Any] | None = None
        model_used = LLM_MODEL
        finish_reason = None
        upstream_resp = None

        yield _sse_event(
            "meta",
            {
                "conversation_id": conversation_id,
                "sources": sources,
                "calculations": calculations,
            },
        )

        try:
            upstream_resp = requests.post(
                LLM_CHAT_URL,
                json=upstream_payload,
                stream=True,
                timeout=LLM_TIMEOUT_SECONDS,
            )

            if not upstream_resp.ok:
                err_msg = _extract_error_message(upstream_resp)
                storage.record_telemetry(
                    kind="chat_stream",
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    status="error",
                    conversation_id=conversation_id,
                    model=LLM_MODEL,
                    error=err_msg[:160],
                )
                yield _sse_event("error", {"error": err_msg, "code": "llm_http_error"})
                return

            for raw_line in upstream_resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except ValueError:
                    continue

                if isinstance(chunk.get("model"), str):
                    model_used = chunk["model"]
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]

                choices = chunk.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        collected_parts.append(piece)
                        yield _sse_event("delta", {"content": piece})

            full_reply = "".join(collected_parts)
            if not full_reply.strip():
                storage.record_telemetry(
                    kind="chat_stream",
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    status="error",
                    conversation_id=conversation_id,
                    model=model_used,
                    error="empty_reply",
                )
                yield _sse_event(
                    "error",
                    {"error": "OpenSet LLM returned an empty response.", "code": "empty_reply"},
                )
                return

            metrics = _compute_metrics(t0, first_token_at, usage, timings, full_reply)
            if calculations:
                metrics["calculations"] = calculations
            saved_msg = None
            if persist and conversation_id:
                saved_msg = storage.add_message(
                    conversation_id,
                    "assistant",
                    full_reply,
                    sources=sources,
                    metrics=metrics,
                )

            storage.record_telemetry(
                kind="chat_stream",
                conversation_id=conversation_id,
                model=model_used,
                prompt_tokens=metrics["prompt_tokens"],
                completion_tokens=metrics["completion_tokens"],
                total_tokens=metrics["total_tokens"],
                ttft_ms=metrics["ttft_ms"],
                total_ms=metrics["total_ms"],
                tokens_per_sec=metrics["tokens_per_sec"],
                prompt_per_sec=metrics["prompt_per_sec"],
                status="ok",
            )

            conv_summary = (
                storage.get_conversation(conversation_id, include_details=False)
                if persist and conversation_id
                else None
            )

            yield _sse_event(
                "done",
                {
                    "conversation_id": conversation_id,
                    "conversation": conv_summary,
                    "message_id": saved_msg["id"] if saved_msg else None,
                    "reply": full_reply,
                    "model": model_used,
                    "finish_reason": finish_reason,
                    "sources": sources,
                    "calculations": calculations,
                    "metrics": metrics,
                },
            )
        except requests.ConnectionError:
            storage.record_telemetry(
                kind="chat_stream",
                total_ms=(time.perf_counter() - t0) * 1000.0,
                status="error",
                conversation_id=conversation_id,
                model=LLM_MODEL,
                error="llm_unreachable",
            )
            yield _sse_event(
                "error",
                {
                    "error": (
                        f"Could not connect to OpenSet LLM at {LLM_CHAT_URL}. "
                        "Make sure OpenSet LLM is running locally (e.g., 'openset-llm serve')."
                    ),
                    "code": "llm_unreachable",
                },
            )
        except requests.Timeout:
            storage.record_telemetry(
                kind="chat_stream",
                total_ms=(time.perf_counter() - t0) * 1000.0,
                status="error",
                conversation_id=conversation_id,
                model=LLM_MODEL,
                error="llm_timeout",
            )
            yield _sse_event(
                "error",
                {
                    "error": f"OpenSet LLM timed out after {LLM_TIMEOUT_SECONDS}s.",
                    "code": "llm_timeout",
                },
            )
        except GeneratorExit:
            # Client aborted stream (Stop Generating); save partial output if meaningful
            partial = "".join(collected_parts).strip()
            if persist and conversation_id and partial:
                metrics = _compute_metrics(t0, first_token_at, usage, timings, partial)
                storage.add_message(
                    conversation_id,
                    "assistant",
                    partial + "\n\n*[Generation stopped]*",
                    sources=sources,
                    metrics=metrics,
                )
        except requests.RequestException as exc:
            yield _sse_event(
                "error",
                {"error": f"Failed to communicate with OpenSet LLM: {exc}", "code": "llm_request_error"},
            )
        finally:
            if upstream_resp is not None:
                upstream_resp.close()

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ---- Conversation History & Management ----


@app.route("/api/conversations", methods=["GET"])
def list_conversations():
    query = request.args.get("q", "")
    items = storage.list_conversations(query=query)
    return jsonify({"conversations": items})


@app.route("/api/conversations", methods=["POST"])
def create_conversation():
    payload = request.get_json(silent=True) or {}
    conv = storage.create_conversation(
        title=str(payload.get("title") or "New Chat"),
        pinned=bool(payload.get("pinned", False)),
        system_prompt=payload.get("system_prompt"),
        temperature=payload.get("temperature"),
        max_tokens=payload.get("max_tokens"),
    )
    return jsonify({"conversation": conv}), 201


@app.route("/api/conversations/import", methods=["POST"])
def import_conversations():
    payload = request.get_json(silent=True) or {}
    chats = payload.get("conversations")
    if not isinstance(chats, list):
        return jsonify({"error": "'conversations' must be a list."}), 400
    imported = storage.import_legacy_conversations(chats)
    return jsonify({"imported": imported, "conversations": storage.list_conversations()})


@app.route("/api/conversations/<conv_id>", methods=["GET"])
def get_conversation(conv_id: str):
    conv = storage.get_conversation(conv_id, include_details=True)
    if not conv:
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify({"conversation": conv})


@app.route("/api/conversations/<conv_id>", methods=["PATCH"])
def update_conversation(conv_id: str):
    payload = request.get_json(silent=True) or {}
    conv = storage.update_conversation(
        conv_id,
        title=payload.get("title") if "title" in payload else None,
        pinned=bool(payload["pinned"]) if "pinned" in payload else None,
        system_prompt=payload.get("system_prompt") if "system_prompt" in payload else None,
        temperature=payload.get("temperature") if "temperature" in payload else None,
        max_tokens=payload.get("max_tokens") if "max_tokens" in payload else None,
    )
    if not conv:
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify({"conversation": conv})


@app.route("/api/conversations/<conv_id>", methods=["DELETE"])
def delete_conversation(conv_id: str):
    deleted = storage.delete_conversation(conv_id)
    if not deleted:
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify({"deleted": True})


@app.route("/api/conversations/<conv_id>/clear", methods=["POST"])
def clear_conversation(conv_id: str):
    if not storage.get_conversation(conv_id, include_details=False):
        return jsonify({"error": "Conversation not found."}), 404
    storage.clear_conversation_messages(conv_id)
    return jsonify({"conversation": storage.get_conversation(conv_id, include_details=True)})


@app.route("/api/conversations", methods=["DELETE"])
def delete_all_conversations():
    storage.delete_all_conversations()
    return jsonify({"deleted_all": True})


@app.route("/api/conversations/<conv_id>/export", methods=["GET"])
def export_conversation(conv_id: str):
    conv = storage.get_conversation(conv_id, include_details=True)
    if not conv:
        return jsonify({"error": "Conversation not found."}), 404

    fmt = request.args.get("format", "pdf").lower()
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in (conv["title"] or "chat"))[:48] or "chat"

    if fmt == "json":
        return Response(
            json.dumps(conv, indent=2),
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.json"'},
        )

    if fmt == "markdown" or fmt == "md":
        lines = [f"# {conv['title']}", f"_Exported locally on {conv['updatedAt']}_", ""]
        for msg in conv.get("messages", []):
            role_label = "You" if msg["role"] == "user" else "Assistant"
            lines.append(f"## {role_label}")
            lines.append(msg["content"])
            lines.append("")
        md_text = "\n".join(lines)
        return Response(
            md_text,
            mimetype="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.md"'},
        )

    pdf_bytes = generate_conversation_pdf(conv)
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}.pdf"',
            "Content-Length": str(len(pdf_bytes)),
        },
    )


# ---- PDF Upload & Document QA ----


@app.route("/api/documents", methods=["GET"])
def list_documents():
    conv_id = request.args.get("conversation_id")
    docs = storage.list_documents(conversation_id=conv_id or None)
    return jsonify({"documents": docs})


@app.route("/api/documents/upload", methods=["POST"])
def upload_document():
    t0 = time.perf_counter()
    if "file" not in request.files:
        return jsonify({"error": "No PDF file provided under 'file' field."}), 400

    uploaded = request.files["file"]
    filename = Path(uploaded.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only .pdf files are supported."}), 400

    raw_bytes = uploaded.read()
    if not raw_bytes:
        return jsonify({"error": "Uploaded PDF is empty."}), 400
    if len(raw_bytes) > MAX_PDF_BYTES:
        return jsonify({"error": f"PDF exceeds maximum size of {MAX_PDF_BYTES // (1024 * 1024)} MB."}), 413
    if not raw_bytes.lstrip().startswith(b"%PDF-"):
        return jsonify({"error": "Invalid PDF file header."}), 400

    conversation_id = request.form.get("conversation_id") or None
    if conversation_id and not storage.get_conversation(conversation_id, include_details=False):
        storage.create_conversation(conv_id=conversation_id)

    try:
        pages = extract_pdf_pages(raw_bytes)
    except Exception as exc:
        return jsonify({"error": f"Failed to parse PDF: {exc}"}), 400

    if not pages:
        return jsonify(
            {
                "error": "No selectable text found in this PDF (scanned image-only PDFs require OCR)."
            }
        ), 422

    chunks = chunk_pages(pages)
    char_count = sum(len(p["text"]) for p in pages)
    doc_id = str(uuid.uuid4())
    doc = storage.save_document(
        doc_id=doc_id,
        conversation_id=conversation_id,
        filename=filename,
        file_size=len(raw_bytes),
        page_count=len(pages),
        chunks=chunks,
        char_count=char_count,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    storage.record_telemetry(
        kind="pdf",
        conversation_id=conversation_id,
        model="pypdf+bm25",
        total_ms=elapsed_ms,
        total_tokens=sum(c["token_count"] for c in chunks),
        status="ok",
    )

    return jsonify({"document": doc, "index_ms": round(elapsed_ms, 1)}), 201


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id: str):
    deleted = storage.delete_document(doc_id)
    if not deleted:
        return jsonify({"error": "Document not found."}), 404
    return jsonify({"deleted": True})


@app.route("/api/documents/search", methods=["POST"])
def search_documents():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query") or "").strip()
    conversation_id = payload.get("conversation_id") or None
    top_k = _clamp_int(payload.get("top_k"), 4, 1, 10)
    chunks = storage.get_chunks_for_search(conversation_id)
    matches = rank_chunks(query, chunks, top_k=top_k)
    return jsonify({"matches": matches})


# ---- Local Voice Input (STT) & Output (TTS) ----


@app.route("/api/voice/status", methods=["GET"])
def voice_status():
    return jsonify(voice_service.get_status())


@app.route("/api/voice/transcribe", methods=["POST"])
def voice_transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided under 'audio' field."}), 400

    audio_file = request.files["audio"]
    raw_bytes = audio_file.read()
    if not raw_bytes:
        return jsonify({"error": "Recorded audio is empty."}), 400
    if len(raw_bytes) > MAX_AUDIO_BYTES:
        return jsonify({"error": "Audio recording exceeds size limit."}), 413

    try:
        result = voice_service.transcribe(raw_bytes)
        storage.record_telemetry(
            kind="stt",
            model=voice_service.get_status()["stt"]["model"],
            total_ms=result["inference_ms"],
            status="ok",
        )
        return jsonify(result)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        storage.record_telemetry(
            kind="stt",
            model="faster-whisper",
            total_ms=0.0,
            status="error",
            error=str(exc)[:160],
        )
        return jsonify({"error": f"Speech-to-text failed: {exc}"}), 400


@app.route("/api/voice/synthesize", methods=["POST"])
def voice_synthesize():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text") or "").strip()
    speed = _clamp_float(payload.get("speed"), 1.0, 0.65, 1.6)

    if not text:
        return jsonify({"error": "Text is required for speech synthesis."}), 400

    try:
        wav_bytes, elapsed_ms = voice_service.synthesize(text, speed=speed)
        storage.record_telemetry(
            kind="tts",
            model=voice_service.get_status()["tts"]["model"],
            total_ms=elapsed_ms,
            status="ok",
        )
        return Response(
            wav_bytes,
            mimetype="audio/wav",
            headers={
                "Content-Length": str(len(wav_bytes)),
                "X-TTS-Latency-Ms": str(elapsed_ms),
                "Cache-Control": "no-store",
            },
        )
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        storage.record_telemetry(
            kind="tts",
            model="piper-tts",
            total_ms=0.0,
            status="error",
            error=str(exc)[:160],
        )
        return jsonify({"error": f"Text-to-speech failed: {exc}"}), 500


# ---- Performance Dashboard / Telemetry ----


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    limit = _clamp_int(request.args.get("limit"), 30, 5, 100)
    telemetry = storage.get_telemetry_summary(limit=limit)
    system = get_system_snapshot(BASE_DIR)
    probe = _probe_llm()
    return jsonify(
        {
            "system": system,
            "llm": {
                "online": probe["llm_online"],
                "model": probe["model"],
                "url": LLM_CHAT_URL,
                "meta": probe["model_meta"],
            },
            "voice": voice_service.get_status(),
            "documents": storage.get_document_stats(),
            "summary": telemetry["summary"],
            "recent_runs": telemetry["recent_runs"],
        }
    )


@app.route("/api/metrics", methods=["DELETE"])
def reset_metrics():
    storage.clear_telemetry()
    return jsonify({"cleared": True})


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
