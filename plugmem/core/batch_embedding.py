"""Batch embeddings before inserting structured memory."""
from __future__ import annotations

from plugmem.core.memory import Memory


_EMBED_BATCH_SIZE = 16


def embed_structured(mem: Memory) -> None:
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
