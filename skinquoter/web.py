import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import logging
from pathlib import Path
from urllib.parse import urlsplit

from .agent import run
from .market import CATALOG, DEMO_DATE, connect, seed, watchlist

LOG = logging.getLogger("skinquoter")


def handler_for(path, model, graph):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, content, media_type="application/json; charset=utf-8"):
            if not isinstance(content, bytes):
                content = json.dumps(content, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            endpoint = urlsplit(self.path).path
            if endpoint == "/":
                self.respond(200, Path(__file__).with_name("index.html").read_bytes(),
                             "text/html; charset=utf-8")
            elif endpoint == "/api/catalog":
                self.respond(200, {"items": [{"sku": sku, "name": item[0], "condition": item[1]}
                                              for sku, item in CATALOG.items()],
                                   "as_of": DEMO_DATE.isoformat(), "ollama": bool(model),
                                   "engine": "langgraph" if graph else "standalone"})
            elif endpoint == "/api/watch":
                with connect(path) as db:
                    self.respond(200, watchlist(db, DEMO_DATE))
            else:
                self.respond(404, {"error": "Страница не найдена."})

        def do_POST(self):
            if self.path not in ("/api/scan", "/api/watch"):
                return self.respond(404, {"error": "Маршрут не найден."})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4096:
                    raise ValueError("Размер запроса должен быть от 1 до 4096 байт.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Запрос должен быть JSON-объектом.")
                sku = data.get("sku")
                if not isinstance(sku, str) or sku not in CATALOG:
                    raise ValueError("Выберите позицию каталога.")
                if self.path == "/api/watch":
                    target = data.get("target")
                    if type(target) is not int or not 1 <= target <= 1_000_000:
                        raise ValueError("Целевая цена должна быть от 1 до 1 000 000 ₽.")
                    with connect(path) as db, db:
                        db.execute("INSERT OR IGNORE INTO watch VALUES (?, ?)", (sku, target))
                        payload = watchlist(db, DEMO_DATE)
                    return self.respond(200, payload)
                question = data.get("question", "")
                if not isinstance(question, str) or len(question) > 500:
                    raise ValueError("Запрос агенту должен содержать не более 500 символов.")
            except (ValueError, UnicodeError) as error:
                return self.respond(400, {"error": str(error)})
            try:
                result = run(path, sku, data.get("price"), data.get("budget"), question, model, graph)
            except ValueError as error:
                return self.respond(400, {"error": str(error)})
            except Exception:
                LOG.exception("Scan failed")
                return self.respond(503, {"error": "Не удалось выполнить оценку. Проверьте журнал сервера "
                                                  "и доступность Ollama при включённой LLM."})
            self.respond(200, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Skin Quoter local marketplace console")
    parser.add_argument("--db", type=Path, default=Path("var/demo.sqlite"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ollama-model")
    parser.add_argument("--standalone", action="store_true", help="Run the same numeric workflow without dependencies")
    args = parser.parse_args()
    graph = not args.standalone and importlib.util.find_spec("langgraph") is not None
    if args.ollama_model and (not graph or importlib.util.find_spec("langchain_ollama") is None):
        parser.error("Установите зависимости LangGraph и LangChain Ollama.")
    seed(args.db)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(args.db, args.ollama_model, graph)) as server:
        print(f"Skin Quoter · http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

