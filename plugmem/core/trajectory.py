"""Batched extraction for long Router trajectory claims."""
from __future__ import annotations

from collections.abc import Iterator

from plugmem.core.memory import Memory
from plugmem.inference.promotion import extract_trajectory_memories


SHORT_TRAJECTORY_LINKS = 8
WINDOW_CHARS = 16_000
_CONTINUATION_OVERLAP = 512
_EMBED_BATCH_SIZE = 16


def structure_trajectory(mem: Memory, links: list[tuple[str, str]]) -> None:
    """Learn from complete ordered windows without first modeling each action."""
    seen = set()
    goal = f"Task goal (context only): {mem.goal[:2048]}\n\n"
    for group, text in _windows(links):
        trajectory_num = len(mem.memory["episodic"])
        mem.memory["episodic"].append([
            {"action": action, "observation": observation, "time": mem.time}
            for action, observation in group
        ])
        for offset in range(0, len(text), WINDOW_CHARS - _CONTINUATION_OVERLAP):
            context = text[offset:offset + WINDOW_CHARS]
            continuation = ""
            if offset:
                continuation = f"Continuing the previous link (action excerpt: {group[0][0][:512]}):\n"
            for item in extract_trajectory_memories(mem.llm, f"{goal}{continuation}{context}"):
                kind = item["type"]
                statement = item[f"{kind}_memory"] = item[f"{kind}_memory"].strip()
                key = (kind, statement)
                if key in seen:
                    continue
                seen.add(key)
                item.update(trajectory_num=trajectory_num, time=mem.time)
                if kind == "semantic":
                    tags = item.get("tags")
                    item["tags"] = list(dict.fromkeys(
                        tag.strip() for tag in tags if isinstance(tag, str) and tag.strip()
                    ))[:8] if isinstance(tags, list) else []
                    item["turn_num"] = None
                else:
                    item["subgoal"] = item["subgoal"].strip()
                mem.memory[kind].append(item)
            if offset + WINDOW_CHARS >= len(text):
                break

    embed_trajectory(mem)


def _windows(links: list[tuple[str, str]]) -> Iterator[tuple[list[tuple[str, str]], str]]:
    group = []
    parts = []
    chars = 0
    for step, (action, observation) in enumerate(links, start=1):
        if not action and not observation:
            continue
        part = f"Link {step}\nAction: {action}\nObservation: {observation}\n\n"
        if group and chars + len(part) > WINDOW_CHARS:
            yield group, "".join(parts)
            group, parts, chars = [], [], 0
        group.append((action, observation))
        parts.append(part)
        chars += len(part)
    if group:
        yield group, "".join(parts)


def embed_trajectory(mem: Memory) -> None:
    episodic = [
        f"{step['observation']}\n{step['action']}"
        for group in mem.memory["episodic"] for step in group
    ]
    semantic = mem.memory["semantic"]
    procedural = mem.memory["procedural"]
    texts = list(dict.fromkeys([
        *episodic,
        *(text for item in semantic for text in [
            item["semantic_memory"], *(tag for tag in item["tags"] if tag not in mem.existing_tags),
        ]),
        *(item[field] for item in procedural if item.get("procedural_memory")
          for field in ("subgoal", "procedural_memory")),
    ]))
    vectors = {}
    for offset in range(0, len(texts), _EMBED_BATCH_SIZE):
        batch = texts[offset:offset + _EMBED_BATCH_SIZE]
        vectors.update(zip(batch, mem.embedder.embed_batch(batch), strict=True))
    mem.memory_embedding["episodic"] = [vectors[text] for text in episodic]
    mem.memory_embedding["semantic"] = [
        {
            "semantic_memory": vectors[item["semantic_memory"]],
            "tags": [None if tag in mem.existing_tags else vectors[tag] for tag in item["tags"]],
        }
        for item in semantic
    ]
    mem.memory_embedding["procedural"] = [
        {field: vectors[item[field]] for field in ("subgoal", "procedural_memory")} if item.get("procedural_memory") else {}
        for item in procedural
    ]
