"""Memory insertion endpoints."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from plugmem.api.auth import require_api_key
from plugmem.api.dependencies import api_lock, get_embedder, get_graph_manager, get_llm
from plugmem.api.routes.extract import extract_candidates
from plugmem.api.schemas import (
    MemoryInsertRequest,
    MemoryInsertResponse,
    ProceduralMemoryInput,
    RouterPromotionRequest,
    SemanticMemoryInput,
)
from plugmem.clients.acu import ACUInferenceError, acu_request_worker, current_acu_request
from plugmem.core.batch_embedding import embed_structured
from plugmem.core.memory import Memory
from plugmem.inference.promotion import InvalidPromotionOutput
from plugmem.inference.retrieving import get_new_subgoal
from plugmem.graph_manager import GraphManager

logger = logging.getLogger(__name__)
lifecycle_logger = logging.getLogger("uvicorn.error.plugmem")
router = APIRouter(prefix="/graphs", tags=["memories"], dependencies=[Depends(require_api_key)])


def _manager() -> GraphManager:
    return get_graph_manager()


@router.post("/{graph_id}/memories", response_model=MemoryInsertResponse)
@acu_request_worker
def insert_memories(graph_id: str, body: MemoryInsertRequest) -> MemoryInsertResponse:
    with api_lock:
        try:
            graph = _manager().get_graph(graph_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Graph '{graph_id}' not found") from None

    if body.mode == "trajectory":
        return _insert_trajectory(graph, body)
    else:
        return _insert_structured(graph, body)


@router.post("/router/promotion", response_model=MemoryInsertResponse, include_in_schema=False)
@acu_request_worker
def promote_router_memories(body: RouterPromotionRequest) -> MemoryInsertResponse:
    request = current_acu_request.get()
    if not request or not request.router_lifecycle:
        raise HTTPException(status_code=404, detail="Not found")
    try:
        extracted = extract_candidates(body.candidates, router=True).memories
    except InvalidPromotionOutput:
        lifecycle_logger.warning("acu_mem_promotion operation=%s invalid_output", request.operation_id)
        raise ACUInferenceError(502, "Invalid Router promotion output") from None
    if not extracted:
        lifecycle_logger.info("acu_mem_promotion operation=%s semantic_written=0 procedural_written=0", request.operation_id)
        return MemoryInsertResponse()

    structured = MemoryInsertRequest(
        mode="structured",
        session_id=body.session_id,
        semantic=[SemanticMemoryInput(**item.model_dump()) for item in extracted if item.type == "semantic"],
        procedural=[ProceduralMemoryInput(**item.model_dump()) for item in extracted if item.type == "procedural"],
    )
    request.operation_embeddings = {}
    gm = _manager()
    with api_lock:
        try:
            graph = gm.get_graph("router")
        except KeyError:
            gm.create_graph("router")
            graph = gm.get_graph("router")
    return _insert_structured(graph, structured, promotion=True)


def _insert_trajectory(graph, body: MemoryInsertRequest) -> MemoryInsertResponse:
    if not body.goal:
        raise HTTPException(status_code=422, detail="'goal' is required for trajectory mode")
    if not body.steps:
        raise HTTPException(status_code=422, detail="'steps' is required for trajectory mode")

    mem = Memory(
        goal=body.goal,
        observation=body.steps[0].observation,
        llm=get_llm(),
        embedder=graph.embedder,
        time=graph.semantic_time,
        session_id=body.session_id,
    )
    for step in body.steps:
        mem.append(action_t0=step.action, observation_t1=step.observation)
    mem.close()
    with api_lock:
        graph.insert(mem)
        stats = graph.storage.get_graph_stats(graph.graph_id)
    return MemoryInsertResponse(status="ok", stats=stats)


def _insert_structured(graph, body: MemoryInsertRequest, *, promotion: bool = False) -> MemoryInsertResponse:
    embedder = graph.embedder if promotion else get_embedder()

    # Build a Memory-like object with pre-structured data
    mem = Memory.__new__(Memory)
    mem.time = graph.semantic_time
    mem.session_id = body.session_id
    mem.llm = get_llm()
    mem.embedder = embedder
    mem.memory = {
        "goal": "",
        "episodic": [],
        "semantic": [],
        "procedural": [],
    }
    mem.memory_embedding = {
        "semantic": [],
        "procedural": [],
    }

    # Episodic: list of trajectories (list of step dicts)
    if body.episodic:
        for trajectory in body.episodic:
            mem.memory["episodic"].append([
                {
                    "observation": step.observation,
                    "action": step.action,
                    "subgoal": step.subgoal,
                    "state": step.state,
                    "reward": step.reward,
                    "time": step.time or graph.semantic_time,
                }
                for step in trajectory
            ])

    # Semantic: embed text + tags
    if body.semantic:
        for sem in body.semantic:
            mem.memory["semantic"].append({
                "semantic_memory": sem.semantic_memory,
                "tags": sem.tags,
                "source": sem.source,
                "confidence": sem.confidence,
            })
            if promotion:
                continue
            # Use pre-computed embeddings if provided, otherwise fall back to embedder
            sem_emb = sem.embedding if sem.embedding is not None else embedder.embed(sem.semantic_memory)
            if sem.tag_embeddings is not None and len(sem.tag_embeddings) == len(sem.tags):
                tag_embs = sem.tag_embeddings
            else:
                tag_embs = [embedder.embed(tag) for tag in sem.tags]
            mem.memory_embedding["semantic"].append({
                "semantic_memory": sem_emb,
                "tags": tag_embs,
            })

    # Procedural: embed subgoal
    if body.procedural:
        for proc in body.procedural:
            mem.memory["procedural"].append({
                "subgoal": proc.subgoal,
                "procedural_memory": proc.procedural_memory,
                "time": graph.semantic_time,
                "return": proc.return_value,
                "source": proc.source,
                "confidence": proc.confidence,
            })
            if promotion:
                continue
            # Use pre-computed embedding if provided, otherwise fall back to embedder
            subgoal_emb = proc.subgoal_embedding if proc.subgoal_embedding is not None else embedder.embed(proc.subgoal)
            mem.memory_embedding["procedural"].append({
                "subgoal": subgoal_emb,
            })

    if promotion:
        with api_lock:
            mem.existing_tags = frozenset(graph.tag2node)
            existing_subgoals = set(graph.subgoal2node)
        embed_structured(mem)
        for item, vectors in zip(mem.memory["procedural"], mem.memory_embedding["procedural"], strict=True):
            subgoal = item["subgoal"]
            if subgoal in existing_subgoals:
                merged = get_new_subgoal(graph.consolidation_llm, subgoal, subgoal,
                                         prompts=graph.prompts, graph_id=graph.graph_id)
                vectors["subgoal"] = embedder.embed(merged)
            existing_subgoals.add(subgoal)
        request = current_acu_request.get()
        with api_lock:
            if request.disconnected.is_set():
                raise ACUInferenceError(502, "Local embedding caller disconnected")
            request.graph_write_started = True
            semantic_before = len(graph.semantic_nodes)
            procedural_before = len(graph.procedural_nodes)
            graph.insert(mem)
            lifecycle_logger.info(
                "acu_mem_promotion operation=%s semantic_written=%d procedural_written=%d",
                request.operation_id,
                len(graph.semantic_nodes) - semantic_before,
                len(graph.procedural_nodes) - procedural_before,
            )
            return MemoryInsertResponse(stats=graph.storage.get_graph_stats(graph.graph_id))

    # Apply insertion duplicate-detection thresholds if provided
    if body.tag_equal_threshold is not None:
        graph.tag_equal.value_threshold = body.tag_equal_threshold
    if body.semantic_equal_threshold is not None:
        graph.semantic_equal.value_threshold = body.semantic_equal_threshold
    if body.procedural_equal_threshold is not None:
        graph.procedural_equal.value_threshold = body.procedural_equal_threshold
    if body.subgoal_equal_threshold is not None:
        graph.subgoal_equal.value_threshold = body.subgoal_equal_threshold

    graph.insert(mem)

    stats = graph.storage.get_graph_stats(graph.graph_id)
    return MemoryInsertResponse(status="ok", stats=stats)
