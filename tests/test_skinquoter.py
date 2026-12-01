from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from skinquoter.agent import run
from skinquoter.market import DEMO_DATE, connect, history, seed
from skinquoter.web import ThreadingHTTPServer, handler_for


class MarketTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "market.sqlite"
        seed(self.path)

    def test_seed_is_idempotent_and_features_are_point_in_time(self):
        with connect(self.path) as db:
            before = db.execute("SELECT COUNT(*) FROM sale").fetchone()[0]
            db.execute("INSERT INTO sale VALUES (?,?,?,?)", ("ember-field", DEMO_DATE.isoformat(), 0, 900000))
            db.commit()
        seed(self.path)
        with connect(self.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM sale").fetchone()[0], before + 1)
            recent = history(db, "ember-field", DEMO_DATE, 14)
            self.assertTrue(recent)
            self.assertTrue(all(row["sold_on"] < DEMO_DATE.isoformat() for row in recent))

    def test_valuation_and_alternatives(self):
        result = run(self.path, "ember-mint", 7600, 6500, graph=False)
        self.assertEqual(result["valuation"]["verdict"], "above")
        self.assertEqual(result["alternatives"][0]["sku"], "ember-mint")
        self.assertTrue(all(item["price"] <= 6500 for item in result["alternatives"]))

    def test_rare_item_abstains(self):
        result = run(self.path, "lunar-mint", 10500, 11000, graph=False)
        self.assertIsNone(result["valuation"]["gap_pct"])
        self.assertEqual(result["valuation"]["verdict"], "insufficient")
        self.assertEqual(result["trace"][1:3], ["sales:14d", "sales:45d"])

    @unittest.skipUnless(importlib.util.find_spec("langgraph"), "LangGraph not installed")
    def test_graph_matches_standalone(self):
        for sku in ("ember-mint", "lunar-mint"):
            graph = run(self.path, sku, 7600, 6500)
            standalone = run(self.path, sku, 7600, 6500, graph=False)
            self.assertEqual(graph.pop("engine"), "langgraph")
            standalone.pop("engine")
            self.assertEqual(graph, standalone)

    @unittest.skipUnless(importlib.util.find_spec("langchain_ollama"), "Ollama adapter not installed")
    def test_model_routes_alternatives_without_valuation(self):
        with patch("langchain_ollama.ChatOllama") as chat:
            chat.return_value.with_structured_output.return_value.invoke.return_value = SimpleNamespace(
                intent="alternatives")
            result = run(self.path, "ember-mint", 7600, 6500, "Подбери альтернативу", "local-model")
        self.assertEqual(result["mode"], "ollama")
        self.assertEqual(result["trace"], ["route:alternatives", "alternatives"])
        self.assertNotIn("valuation", result)

    @contextmanager
    def server(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.path, None, False)) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join()

    def test_http_and_watch_persistence(self):
        with self.server() as base:
            def post(endpoint, data):
                with urlopen(Request(base + endpoint, data=json.dumps(data).encode()), timeout=5) as response:
                    return json.load(response)

            with urlopen(base, timeout=5) as response:
                self.assertIn(b"Skin Quoter", response.read())
            self.assertEqual(post("/api/scan", {"sku": "ember-mint", "price": 7600, "budget": 6500})[
                "valuation"]["verdict"], "above")
            item = {"sku": "ember-field", "target": 5000}
            for _ in range(2):
                result = post("/api/watch", item)
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0]["matches"][0]["price"], 4850)
            with self.assertRaises(HTTPError) as raised:
                post("/api/scan", {"sku": "ember-mint", "price": True, "budget": 6500})
            self.assertEqual(raised.exception.code, 400)
            raised.exception.close()

