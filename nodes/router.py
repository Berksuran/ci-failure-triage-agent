import os
import re
from collections.abc import Callable
from typing import Literal

import httpx
from pydantic import BaseModel

from state import State


class RouteDecision(BaseModel):
    route: Literal["READ_FILE", "GENERAL_CHAT"]
    file_path: str | None


_TXT_PATH = re.compile(r"[\w./\\:-]+\.txt\b", re.IGNORECASE)
_FILE_VERB = re.compile(r"\b(read|open|reading|opening)\b", re.IGNORECASE)


def classify_keyword(text: str) -> RouteDecision:
    path_match = _TXT_PATH.search(text)
    if path_match or _FILE_VERB.search(text):
        return RouteDecision(
            route="READ_FILE",
            file_path=path_match.group(0) if path_match else None,
        )
    return RouteDecision(route="GENERAL_CHAT", file_path=None)


# Read at import time, so load_dotenv() must run before this module is imported.
D3_API_KEY = os.getenv("D3_API_KEY")
D3_BASE_URL = os.getenv("D3_BASE_URL", "https://decision.vllm-sr.ai")
D3_MODEL = os.getenv("D3_MODEL", "vllm-sr/d3-ultra")
# The service ends a call after 30 s; wait a little longer so its 504 can arrive.
D3_TIMEOUT_SECONDS = 35.0

_D3_ERRORS = {
    400: "D3 rejected the request (400)",
    401: "D3 API key is missing or invalid (401)",
    504: "D3 took longer than its 30 s limit (504)",
}


def ask_d3_route(text: str) -> dict:
    """Return D3's raw answer for the route question: choice, probabilities, confidence."""
    if not D3_API_KEY:
        raise RuntimeError("D3_API_KEY is not set. Add it to .env.")
    body = {
        "model": D3_MODEL,
        "state": text,
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Does this message ask to read or open a file, or is it ordinary chat?",
                "criteria": {
                    "READ_FILE": "The user wants the contents of a file read or opened",
                    "GENERAL_CHAT": "Ordinary conversation, including figurative uses of words like read",
                },
            }
        },
    }
    try:
        response = httpx.post(
            f"{D3_BASE_URL}/v1/systemone",
            json=body,
            headers={"Authorization": f"Bearer {D3_API_KEY}"},
            timeout=D3_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as exc:
        raise RuntimeError(f"D3 did not answer within {D3_TIMEOUT_SECONDS} s") from exc
    if response.status_code != 200:
        prefix = _D3_ERRORS.get(response.status_code, f"D3 error {response.status_code}")
        raise RuntimeError(f"{prefix}: {response.text}")
    return response.json()["answers"]["route"]


def classify_with_d3(text: str) -> RouteDecision:
    route = ask_d3_route(text)["choice"]
    if route == "GENERAL_CHAT":
        return RouteDecision(route="GENERAL_CHAT", file_path=None)
    path_match = _TXT_PATH.search(text)
    return RouteDecision(
        route="READ_FILE",
        file_path=path_match.group(0) if path_match else None,
    )


# Any function with this shape can be the router's classifier: text in, RouteDecision out.
CLASSIFIER: Callable[[str], RouteDecision] = classify_with_d3


def router(state: State) -> dict:
    decision = CLASSIFIER(state["user_input"])
    print(f"[D3 ROUTER] route={decision.route} | file_path={decision.file_path}")
    return {"route": decision.route, "file_path": decision.file_path}
