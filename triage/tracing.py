"""Optional Langfuse tracing. Missing keys skip the client entirely.

Spans record ids, labels, sizes, and token counts. Log bodies stay out of
the export, and a tracing error never fails a triage run.
"""

import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlparse

from triage.sources.base import scrub_secrets

_DROP_PREFIXES = (
    "gen_ai.prompt",
    "gen_ai.completion",
    "gen_ai.input.messages",
    "gen_ai.output.messages",
)
_MAX_ATTRIBUTE = 2000

_client = None
_started = False
_exporter = None
clients_created = 0
_timings: ContextVar[list[tuple[str, float]] | None] = ContextVar("triage_trace_timings", default=None)
_active: ContextVar[bool] = ContextVar("triage_trace_active", default=False)


def tracing_base_url() -> str:
    raw = os.getenv("LANGFUSE_BASE_URL", "").strip()
    return raw or "https://cloud.langfuse.com"


def tracing_enabled() -> bool:
    public = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    return bool(public and secret)


def tracing_line() -> str:
    if not tracing_enabled():
        return "tracing: disabled (no keys)"
    host = urlparse(tracing_base_url()).netloc or tracing_base_url()
    return "tracing: enabled (" + host + ")"


def clip(text: str, limit: int) -> str:
    cleaned, _counts = scrub_secrets(text)
    if len(cleaned) > limit:
        return cleaned[:limit]
    return cleaned


def _drop_key(key: str) -> bool:
    return any(key == prefix or key.startswith(prefix + ".") for prefix in _DROP_PREFIXES)


def _masked_attribute(value):
    if isinstance(value, str):
        cleaned = clip(value, _MAX_ATTRIBUTE)
        if cleaned != value:
            return cleaned
        return None
    if isinstance(value, (list, tuple)) and value and all(isinstance(item, str) for item in value):
        cleaned = tuple(clip(item, _MAX_ATTRIBUTE) for item in value)
        if cleaned != tuple(value):
            return cleaned
    return None


def mask_otel_spans(*, params):
    """Scrub exported attributes. A raise drops the batch instead of sending it."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        delete = []
        replace = {}
        for key, value in span.attributes.items():
            if _drop_key(key):
                delete.append(key)
                continue
            masked = _masked_attribute(value)
            if masked is not None:
                replace[key] = masked
        if delete or replace:
            patches[identifier] = OtelSpanPatch(
                delete_attributes=tuple(delete),
                set_attributes=replace,
            )
    if not patches:
        return None
    return MaskOtelSpansResult(span_patches=patches)


def tracing_client():
    """The Langfuse client, or None when either key is missing."""
    global _client, _started, clients_created
    if _started:
        return _client
    _started = True
    if not tracing_enabled():
        return None
    try:
        from langfuse import Langfuse

        kwargs = {
            "public_key": os.environ["LANGFUSE_PUBLIC_KEY"].strip(),
            "secret_key": os.environ["LANGFUSE_SECRET_KEY"].strip(),
            "base_url": tracing_base_url(),
            "mask_otel_spans": mask_otel_spans,
        }
        if _exporter is not None:
            kwargs["span_exporter"] = _exporter
        clients_created += 1
        _client = Langfuse(**kwargs)
    except Exception:
        _client = None
    return _client


def install_span_exporter(exporter) -> None:
    """Test hook. Production leaves the exporter unset."""
    global _exporter
    reset_tracing()
    _exporter = exporter


def reset_tracing() -> None:
    global _client, _started, _exporter, clients_created
    client = _client
    _client = None
    _started = False
    _exporter = None
    clients_created = 0
    if client is not None:
        try:
            client.shutdown()
        except Exception:
            pass
    try:
        from langfuse._client.resource_manager import LangfuseResourceManager

        LangfuseResourceManager.reset()
    except Exception:
        pass


def flush_tracing() -> None:
    if _client is None:
        return
    try:
        _client.flush()
    except Exception:
        return


def shutdown_tracing() -> None:
    global _client, _started
    client = _client
    _client = None
    _started = False
    if client is None:
        return
    try:
        client.shutdown()
    except Exception:
        return


def span_update(obs, **fields) -> None:
    if obs is None:
        return
    payload = {}
    for key, value in fields.items():
        if value is None:
            continue
        payload[key] = _scrub_value(value)
    if not payload:
        return
    try:
        obs.update(**payload)
    except Exception:
        return


def _scrub_value(value):
    if isinstance(value, str):
        return clip(value, _MAX_ATTRIBUTE)
    if isinstance(value, dict):
        return {str(key): _scrub_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_value(item) for item in value]
    return value


def history_fields(attempts) -> dict:
    return {
        "passed_on_retry": bool(attempts.passed_on_retry),
        "attempts": list(attempts.attempts),
        "history_complete": bool(attempts.history_complete),
        "note": clip(str(attempts.note or ""), 200),
    }


@contextmanager
def observation(name: str, *, as_type: str = "span", model: str | None = None):
    timings = _timings.get()
    started = _now()
    client = tracing_client() if _active.get() else None
    manager = None
    obs = None
    if client is not None:
        try:
            kwargs = {"as_type": as_type, "name": name}
            if model:
                kwargs["model"] = model
            manager = client.start_as_current_observation(**kwargs)
            obs = manager.__enter__()
        except Exception:
            manager = None
            obs = None
    try:
        yield obs
    finally:
        if timings is not None:
            timings.append((name, _now() - started))
        if manager is not None:
            try:
                manager.__exit__(None, None, None)
            except Exception:
                pass


@contextmanager
def triage_trace(run_ref: str):
    timings: list[tuple[str, float]] = []
    timings_token = _timings.set(timings)
    active_token = _active.set(True)
    started = _now()
    manager = None
    root = None
    trace_id = ""
    try:
        client = tracing_client()
        if client is not None:
            try:
                manager = client.start_as_current_observation(
                    as_type="span",
                    name="triage",
                    input={"run_ref": clip(run_ref, 200)},
                )
                root = manager.__enter__()
                trace_id = client.get_current_trace_id() or ""
            except Exception:
                manager = None
                root = None
                trace_id = ""
        yield root, trace_id, timings
    finally:
        timings.append(("triage", _now() - started))
        if manager is not None:
            try:
                manager.__exit__(None, None, None)
            except Exception:
                pass
        _timings.reset(timings_token)
        _active.reset(active_token)


def note_root(root, update: dict) -> None:
    if root is None or not isinstance(update, dict):
        return
    event = update.get("event")
    if event is not None and hasattr(event, "redactions"):
        span_update(root, metadata={"redactions": dict(event.redactions or {})})
    output = {}
    if update.get("final_label"):
        output["final_label"] = str(update.get("final_label"))
        output["decided_by"] = str(update.get("decided_by") or "")
        output["disagreement"] = bool(update.get("disagreement"))
    elif update.get("error"):
        output["error"] = clip(str(update["error"]).split(":", 1)[0], 80)
    if output:
        span_update(root, output=output)


def format_trace(trace_id: str, timings: list[tuple[str, float]]) -> str:
    if not trace_id:
        return ""
    base = tracing_base_url().rstrip("/")
    rendered = " ".join(name + "=" + f"{seconds:.2f}s" for name, seconds in timings)
    return "trace: " + trace_id + " " + base + "/trace/" + trace_id + "\nspans: " + rendered


def _now() -> float:
    return time.perf_counter()
