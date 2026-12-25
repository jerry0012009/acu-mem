"""Promotion-gate extraction endpoint.

Takes a list of candidates (failure_delta / correction text windows)
and asks the configured LLM to emit 0–N structured memory nodes.
The endpoint does not write to a graph — the adapter is responsible
for posting the returned memories to /memories with the desired graph_id.
This keeps the contract orthogonal: the adapter owns graph routing,
the server owns LLM access.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from pydantic import ValidationError

from plugmem.api.auth import require_api_key
from plugmem.api.dependencies import get_llm
from plugmem.api.schemas import (
    CandidateInput,
    ExtractRequest,
    ExtractResponse,
    ExtractedMemory,
    RouterPromotionCandidate,
)
from plugmem.clients.acu import acu_request_worker
from plugmem.inference.promotion import InvalidPromotionOutput, extract_coding_memories

logger = logging.getLogger(__name__)
router = APIRouter(tags=["extract"], dependencies=[Depends(require_api_key)])


@router.post("/extract", response_model=ExtractResponse)
@acu_request_worker
def extract(body: ExtractRequest) -> ExtractResponse:
    return extract_candidates(body.candidates)


def extract_candidates(
    candidates: list[CandidateInput | RouterPromotionCandidate],
    *,
    router: bool = False,
) -> ExtractResponse:
    if not candidates:
        return ExtractResponse(memories=[])

    windows = [_candidate_payload(candidate) for candidate in candidates]
    llm = get_llm()
    raw = extract_coding_memories(llm, windows, router=router)

    memories = []
    for m in raw:
        try:
            memories.append(ExtractedMemory(**m))
        except ValidationError:
            logger.info("extract: dropping invalid memory")

    if router and raw and not memories:
        raise InvalidPromotionOutput

    return ExtractResponse(memories=memories)


def _candidate_payload(candidate: CandidateInput | RouterPromotionCandidate) -> dict:
    payload = {"kind": candidate.kind, "window": candidate.window}
    content = getattr(candidate, "content", None)
    if content is not None:
        payload["content"] = [
            _content_part_payload(part.model_dump(exclude_none=True))
            for part in content
        ]
    return payload


def _content_part_payload(part: dict) -> dict:
    if part.get("type") != "image_url":
        return part
    return {
        "type": "image_url",
        "image_url": {"url": part["image_url"]["url"]},
    }
