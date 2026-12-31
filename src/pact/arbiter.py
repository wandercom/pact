"""Arbiter integration — HTTP client for the Arbiter trust gate.

Phase 8.5: POST access_graph.json to Arbiter /register endpoint.
Handles HUMAN_GATE responses and soak requirements.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import closing
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_MAX_ERROR_BODY_BYTES = 1024 * 1024
_ERROR_BODY_TIMEOUT = 5.0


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


def _post(req: Request) -> dict:
    with urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def _read_error_body(error: HTTPError) -> dict:
    """Keep a readable HTTP error body even if closing the stream fails."""
    data = None
    try:
        with closing(error):
            body = error.read(_MAX_ERROR_BODY_BYTES + 1)
            if len(body) > _MAX_ERROR_BODY_BYTES:
                logger.debug("Arbiter error response exceeds %d bytes", _MAX_ERROR_BODY_BYTES)
                return {}
            data = json.loads(body)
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
        data = await asyncio.to_thread(_post, req)
    except URLError as e:
        failure = str(e)
        data = {}
        if isinstance(e, HTTPError):
            try:
                async with asyncio.timeout(_ERROR_BODY_TIMEOUT):
                    data = await asyncio.to_thread(_read_error_body, e)
            except TimeoutError:
                logger.debug("Timed out reading Arbiter error response")
    except Exception as e:
        logger.error("Arbiter registration error: %s", e)
        return ArbiterResponse(raw={"error": str(e)})

    required = data.get("HUMAN_GATE") == "required"
    if failure is not None and not required:
        logger.error("Arbiter registration failed: %s", failure)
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
