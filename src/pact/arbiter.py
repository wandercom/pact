"""Arbiter integration — HTTP client for the Arbiter trust gate.

Phase 8.5: POST access_graph.json to Arbiter /register endpoint.
Handles HUMAN_GATE responses and soak requirements.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import closing
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ArbiterResponse(BaseModel):
    """Response from Arbiter /register endpoint."""
    human_gate_required: bool = False
    soak_requirements: dict = {}
    blast_radius: dict = {}
    trust_summary: dict = {}
    raw: dict = {}


def resolve_arbiter_endpoint(config_endpoint: str = "") -> str:
    """Resolve Arbiter endpoint from config or environment."""
    return config_endpoint or os.environ.get("ARBITER_ENDPOINT", "")


def _read_error_body(error: URLError) -> dict:
    """Keep a readable HTTP error body even if closing the stream fails."""
    if not isinstance(error, HTTPError):
        return {}
    data = None
    try:
        with closing(error):
            data = json.loads(error.read())
    except Exception as e:
        logger.debug("Could not read or close Arbiter error response: %s", e)
    return data if isinstance(data, dict) else {}


async def register_with_arbiter(
    endpoint: str,
    access_graph: dict,
) -> ArbiterResponse:
    """POST access_graph.json to Arbiter /register endpoint.

    Returns ArbiterResponse with gate decisions.
    """
    url = f"{endpoint.rstrip('/')}/register"
    body = json.dumps(access_graph).encode()
    req = Request(url, data=body, headers={"Content-Type": "application/json"})

    failure = None
    try:
        with urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
    except URLError as e:
        logger.error("Arbiter registration failed: %s", e)
        failure = str(e)
        data = _read_error_body(e)
    except Exception as e:
        logger.error("Arbiter registration error: %s", e)
        return ArbiterResponse(raw={"error": str(e)})

    required = data.get("HUMAN_GATE") == "required"
    if failure is not None and not required:
        return ArbiterResponse(raw={"error": failure})

    def summary(name: str) -> dict:
        value = data.get(name, {})
        if required and not isinstance(value, dict):
            return {}
        return value

    return ArbiterResponse(
        human_gate_required=required,
        soak_requirements=summary("soak_requirements"),
        blast_radius=summary("blast_radius"),
        trust_summary=summary("trust_summary"),
        raw=data,
    )
