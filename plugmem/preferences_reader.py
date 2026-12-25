"""Read the existing Chroma records for the authenticated Console preferences view."""
from __future__ import annotations

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import re
import socketserver
import sqlite3
from threading import BoundedSemaphore
from time import monotonic
from urllib.parse import parse_qs, urlsplit

KINDS = ("semantic", "procedural", "episodic")
PAGE_SIZE = 10
E5_NAMESPACE = "e5u8-761b726d-"


def load_accounts(path: Path) -> dict[str, str]:
    accounts = json.loads(path.read_text())
    if not isinstance(accounts, dict) or any(
        not re.fullmatch(r"[1-9][0-9]{0,17}", user)
        or not isinstance(namespace, str)
        or not re.fullmatch(r"[a-z0-9]{1,24}", namespace.removeprefix(E5_NAMESPACE))
        for user, namespace in accounts.items()
    ) or len({namespace.removeprefix(E5_NAMESPACE) for namespace in accounts.values()}) != len(accounts):
        raise ValueError("Expected a one-to-one ACU account to tenant mapping")
    return accounts


def read_preferences(database, tenant, query):
    if tenant is None:
        return {"version": 1, "available": False}
    project = query.get("project", "")
    kind = query.get("kind", "semantic")
    search = query.get("q", "").strip()
    offset = int(query.get("offset", "0"))
    entry = query.get("entry", "")
    if (kind not in KINDS or not 0 <= offset <= 100000 or len(search) > 120 or
            len(project) > 512 or (entry and not re.fullmatch(r"[0-9]{1,18}", entry))):
        raise ValueError("Invalid preferences query")

    prefix = f"acu-{tenant}_"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        deadline = monotonic() + 2
        db.set_progress_handler(lambda: int(monotonic() > deadline), 10000)
        db.create_function("casefold", 1, lambda value: (value or "").casefold(), deterministic=True)
        collections = dict(db.execute("SELECT name,id FROM collections WHERE substr(name,1,?)=?", (len(prefix), prefix)))
        projects = sorted({name[len(prefix):-(len(k) + 1)] for name in collections for k in KINDS if name.endswith("_" + k)})
        if project and project not in projects:
            raise LookupError("Unknown project")
        if not project and projects:
            project = next((name for name in projects if db.execute("""
                SELECT 1 FROM segments s JOIN embeddings e ON e.segment_id=s.id
                WHERE s.scope='METADATA' AND s.collection IN (?,?,?) LIMIT 1
                """, tuple(collections.get(f"{prefix}{name}_{k}") for k in KINDS)).fetchone()), projects[0])
        segments = {k: [row[0] for row in db.execute("SELECT id FROM segments WHERE scope='METADATA' AND collection=?", (collections.get(f"{prefix}{project}_{k}"),))] for k in KINDS}
        if any(len(rows) > 1 for rows in segments.values()):
            raise RuntimeError("Unexpected Chroma segment layout")
        segment = {k: next(iter(rows), None) for k, rows in segments.items()}
        counts = {k: db.execute("SELECT count(*) FROM embeddings WHERE segment_id=?", (segment[k],)).fetchone()[0] for k in KINDS}
        matching = """FROM embeddings e LEFT JOIN embedding_metadata doc ON doc.id=e.id AND doc.key='chroma:document'
                      WHERE e.segment_id=? AND instr(casefold(doc.string_value),?)>0"""
        params = (segment[kind], search.casefold())
        total = db.execute("SELECT count(*) " + matching, params).fetchone()[0] if search else counts[kind]
        if not search:
            matching = "FROM embeddings e WHERE e.segment_id=?"
            params = (segment[kind],)
        if entry:
            rows = list(db.execute("SELECT e.id,e.embedding_id FROM embeddings e WHERE e.segment_id=? AND e.embedding_id=?", (segment[kind], entry)))
            if not rows:
                raise LookupError("Unknown entry")
        else:
            rows = list(db.execute("SELECT e.id,e.embedding_id " + matching + " ORDER BY e.id DESC LIMIT ? OFFSET ?", (*params, PAGE_SIZE, offset)))

        items = []
        for row_id, node_id in rows:
            metadata = {key: next((v for v in (text, integer, boolean) if v is not None), None)
                        for key, text, integer, boolean in db.execute(
                            "SELECT key,string_value,int_value,bool_value FROM embedding_metadata WHERE id=?", (row_id,))}
            text = metadata.get("chroma:document") or ""
            tags = json.loads(metadata.get("tags") or "[]")
            related = []
            if kind != "episodic":
                for episodic_id in json.loads(metadata.get("episodic_ids") or "[]"):
                    if db.execute("SELECT 1 FROM embeddings WHERE segment_id=? AND embedding_id=?", (segment["episodic"], str(episodic_id))).fetchone():
                        related.append({"kind": "episodic", "id": str(episodic_id)})
            else:
                for k in ("semantic", "procedural"):
                    related.extend({"kind": k, "id": eid} for (eid,) in db.execute("""
                        SELECT e.embedding_id FROM embeddings e JOIN embedding_metadata m ON m.id=e.id AND m.key='episodic_ids'
                        WHERE e.segment_id=? AND EXISTS (SELECT 1 FROM json_each(m.string_value) WHERE CAST(value AS TEXT)=?)
                        ORDER BY e.id DESC LIMIT 20""", (segment[k], node_id)))
            item = {"id": node_id, "title": str(metadata.get("subgoal") or next((line.strip() for line in text.splitlines() if line.strip()), ""))[:96],
                    "text": text[:12000], "tags": [t[:100] for t in tags[:20] if isinstance(t, str)], "related": related[:40]}
            for field in ("source", "date", "session_id", "subgoal", "observation", "action", "state", "reward"):
                if isinstance(metadata.get(field), str) and metadata[field]:
                    item[field] = metadata[field][:4000 if field in ("observation", "action", "state", "reward") else 512]
            if kind == "episodic" and isinstance(metadata.get("time"), str) and metadata["time"]:
                item["time"] = metadata["time"][:512]
            if kind == "semantic" and metadata.get("is_active") is not None:
                item["active"] = bool(metadata["is_active"])
            items.append(item)
    return {"version": 1, "available": True, "projects": projects, "project": project,
            "kind": kind, "counts": counts, "total": total, "offset": offset, "limit": PAGE_SIZE, "items": items}


class Reader(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 16
    workers = BoundedSemaphore(4)

    def process_request(self, request, client_address):
        if not self.workers.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            request.settimeout(4)
            super().process_request(request, client_address)
        except Exception:
            self.workers.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.workers.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        path = urlsplit(self.path)
        user = self.headers.get("X-ACU-User-ID", "")
        try:
            if path.path != "/preferences" or not re.fullmatch(r"[1-9][0-9]{0,17}", user):
                raise LookupError("Unknown route")
            query = {key: val[-1] for key, val in parse_qs(path.query, max_num_fields=5).items()}
            reply = read_preferences(self.server.database, self.server.accounts.get(user), query)
            code = 200
        except ValueError:
            reply, code = {"error": "Invalid preferences query"}, 400
        except LookupError:
            reply, code = {"error": "Preferences entry not found"}, 404
        except (RuntimeError, sqlite3.Error):
            reply, code = {"error": "Preferences unavailable"}, 503
        body = json.dumps(reply, ensure_ascii=False).encode()
        self.send_response_only(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--accounts", required=True, type=Path)
    parser.add_argument("--socket", required=True, type=Path)
    args = parser.parse_args()
    accounts = load_accounts(args.accounts)
    if args.socket.is_socket():
        args.socket.unlink()
    with Reader(str(args.socket), Handler) as server:
        args.socket.chmod(0o600)
        server.database = args.db.resolve()
        server.accounts = accounts
        server.serve_forever()


if __name__ == "__main__":
    main()
