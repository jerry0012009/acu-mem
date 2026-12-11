"""Memory insertion endpoints."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from plugmem.api.auth import require_api_key
from plugmem.api.dependencies import api_lock, get_embedder, get_graph_manager, get_llm
from plugmem.api.schemas import MemoryInsertRequest, MemoryInsertResponse
from plugmem.clients.acu import ACUInferenceError, acu_request_worker, current_acu_request
from plugmem.core.memory import Memory
from plugmem.core.trajectory import SHORT_TRAJECTORY_LINKS, WINDOW_CHARS, embed_trajectory, structure_trajectory
from plugmem.inference.retrieving import get_new_subgoal
from plugmem.graph_manager import GraphManager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/graphs", tags=["memories"], dependencies=[Depends(require_api_key)])


def _manager() -> GraphManager:
    return get_graph_manager()


@router.post("/{graph_id}/memories", response_model=MemoryInsertResponse)
@acu_request_worker
def insert_memories(graph_id: str, body: MemoryInsertRequest) -> MemoryInsertResponse:
    gm = _manager()

    request = current_acu_request.get()
    if request and request.router_lifecycle and body.mode != "trajectory":
        raise HTTPException(status_code=422, detail="Router learning requires a trajectory")
    with api_lock:
        try:
            graph = gm.get_graph(graph_id)
        except KeyError:
            if not request or not request.router_lifecycle:
                raise HTTPException(status_code=404, detail=f"Graph '{graph_id}' not found") from None
            gm.create_graph(graph_id)
            graph = gm.get_graph(graph_id)

    if body.mode == "trajectory":
        return _insert_trajectory(graph, body)
    else:
        return _insert_structured(graph, body)


def _insert_trajectory(graph, body: MemoryInsertRequest) -> MemoryInsertResponse:
    if not body.goal:
        raise HTTPException(status_code=422, detail="'goal' is required for trajectory mode")
    if not body.steps:
        raise HTTPException(status_code=422, detail="'steps' is required for trajectory mode")

    request = current_acu_request.get()
    router_learning = request is not None and request.router_lifecycle
    existing_tags = frozenset()
    if router_learning:
        request.operation_embeddings = {}
        with api_lock:
            existing_tags = frozenset(graph.tag2node)

    llm = get_llm()
    embedder = graph.embedder

    mem = Memory(
        goal=body.goal,
        observation=body.steps[0].observation,
        llm=llm,
        embedder=embedder,
        time=graph.semantic_time,
        session_id=body.session_id,
        existing_tags=existing_tags,
    )
    if router_learning and (
        len(body.steps) > SHORT_TRAJECTORY_LINKS
        or sum(len(step.action) + len(step.observation) for step in body.steps) > WINDOW_CHARS
    ):
        structure_trajectory(mem, [(step.action, step.observation) for step in body.steps])
    else:
        for step in body.steps:
            mem.append(action_t0=step.action, observation_t1=step.observation)
        if router_learning and body.steps[-1].observation:
            # In PlugMem a step's observation follows its action. The terminal
            # observation needs one last link to become an episodic observation.
            mem.append(action_t0="", observation_t1="")
        mem.close()
        if router_learning:
            for kind in ("semantic", "procedural"):
                for item in mem.memory[kind]:
                    item.setdefault("confidence", 0.6)
    if request and request.embedding_role == "passage":
        if "episodic" not in mem.memory_embedding:
            embed_trajectory(mem)
        existing_subgoals = set(graph.subgoal2node)
        for item, vectors in zip(mem.memory["procedural"], mem.memory_embedding["procedural"], strict=True):
            if not item.get("procedural_memory"):
                continue
            subgoal = item["subgoal"]
            if subgoal in existing_subgoals:
                merged = get_new_subgoal(graph.consolidation_llm, subgoal, subgoal,
                                         prompts=graph.prompts, graph_id=graph.graph_id)
                vectors["subgoal"] = embedder.embed(merged)
            existing_subgoals.add(subgoal)
    with api_lock:
        if request and request.embedding_role == "passage":
            if request.disconnected.is_set():
                raise ACUInferenceError(502, "Local embedding caller disconnected")
            request.graph_write_started = True
        graph.insert(mem)
        stats = graph.storage.get_graph_stats(graph.graph_id)
    return MemoryInsertResponse(status="ok", stats=stats)


def _insert_structured(graph, body: MemoryInsertRequest) -> MemoryInsertResponse:
    embedder = get_embedder()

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
            # Use pre-computed embedding if provided, otherwise fall back to embedder
            subgoal_emb = proc.subgoal_embedding if proc.subgoal_embedding is not None else embedder.embed(proc.subgoal)
            mem.memory_embedding["procedural"].append({
                "subgoal": subgoal_emb,
            })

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
