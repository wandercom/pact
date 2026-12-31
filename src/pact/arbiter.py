"""Arbiter integration — HTTP client for the Arbiter trust gate.

Phase 8.5: POST access_graph.json to Arbiter /register endpoint.
Handles HUMAN_GATE responses and soak requirements.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import closing, suppress
from threading import Thread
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


def _read_error_body(error: HTTPError) -> dict:
    """Bound the read and keep any decoded response even if closing stalls."""
    data: dict = {}

    def read() -> None:
        nonlocal data
        try:
            with closing(error):
                body = error.read(_MAX_ERROR_BODY_BYTES + 1)
                if len(body) > _MAX_ERROR_BODY_BYTES:
                    logger.debug("Arbiter error response exceeds %d bytes", _MAX_ERROR_BODY_BYTES)
                    return
                decoded = json.loads(body)
                if isinstance(decoded, dict):
                    data = decoded
        except Exception as e:
            logger.debug("Could not read or close Arbiter error response: %s", e)

    # An open response must not queue behind other users of the default pool.
    # The reader owns the stream even if the caller stops waiting for it.
    reader = Thread(target=read, daemon=True)
    try:
        reader.start()
    except RuntimeError as e:
        logger.debug("Could not start Arbiter error reader: %s", e)
        with suppress(Exception):
            error.close()
        return {}

    # Bound the wait without yielding to another run_once, which could
    # otherwise save stale active state over the pending pause.
    reader.join(timeout=_ERROR_BODY_TIMEOUT)
    if reader.is_alive():
        logger.debug("Timed out reading or closing Arbiter error response")
    return data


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
        failure = str(e)
        data = _read_error_body(e) if isinstance(e, HTTPError) else {}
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
