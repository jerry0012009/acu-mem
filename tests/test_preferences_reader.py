import sqlite3
import tempfile
from pathlib import Path
import unittest

from plugmem.preferences_reader import read_preferences


class PreferenceReaderTest(unittest.TestCase):
    def test_only_owned_records_and_real_cross_links_are_returned(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chroma.sqlite3"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE collections (id TEXT, name TEXT);
                    CREATE TABLE segments (id TEXT, scope TEXT, collection TEXT);
                    CREATE TABLE embeddings (id INTEGER, segment_id TEXT, embedding_id TEXT);
                    CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT, int_value INTEGER, bool_value INTEGER);
                    INSERT INTO collections VALUES ('1','acu-alice_demo_semantic'), ('2','acu-alice_demo_episodic'),
                        ('3','acu-alice_demo_procedural'), ('4','acu-bob_other_semantic');
                    INSERT INTO segments VALUES ('a','METADATA','1'), ('b','METADATA','2'),
                        ('c','METADATA','3'), ('d','METADATA','4');
                    INSERT INTO embeddings VALUES (1,'a','1'),(2,'b','1'),(3,'d','1');
                    INSERT INTO embedding_metadata (id,key,string_value) VALUES
                        (1,'chroma:document','Use pnpm'),(1,'episodic_ids','[1,99]'),
                        (2,'observation','Build failed'),(3,'chroma:document','Bob uses yarn');
                """)
            view = read_preferences(path, "alice", {"q": "PNPM"})
            self.assertEqual(view["projects"], ["demo"])
            self.assertEqual(view["counts"], {"semantic": 1, "episodic": 1, "procedural": 0})
            self.assertEqual(view["items"][0]["related"], [{"kind": "episodic", "id": "1"}])
            case = read_preferences(path, "alice", {"kind": "episodic", "entry": "1"})["items"][0]
            self.assertEqual(case["observation"], "Build failed")
            self.assertEqual(case["related"], [{"kind": "semantic", "id": "1"}])
            self.assertEqual(read_preferences(path, "alice", {"kind": "procedural"})["items"], [])
            with self.assertRaises(LookupError):
                read_preferences(path, "alice", {"project": "other"})
            self.assertEqual(read_preferences(path, None, {}), {"version": 1, "available": False})
