import os
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from src.config import FRONTEND_DIR
from src.crawler import load_documents
from src.engine import SemanticSearch, build_engine, method_label, run_search
from src.indexing import BooleanQueryError, boolean_search


def create_app():
    docs = load_documents()
    engine = build_engine(docs)
    sem = SemanticSearch(docs)
    sem_lock = threading.Lock()
    app = FastAPI(title="SENTINEL - Cyber Security Search Engine")

    class SearchReq(BaseModel):
        query: str
        mode: str = "hybrid"
        top_k: int = 10

    class BoolReq(BaseModel):
        query: str

    @app.get("/")
    def home():
        path = os.path.join(FRONTEND_DIR, "index.html")
        if os.path.exists(path):
            return FileResponse(path)
        return HTMLResponse("<h3>frontend/index.html not found</h3>", status_code=404)

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/api/stats")
    def stats():
        return {"documents": engine.N, "vocabulary": engine.vocabulary_size, "tokens": engine.total_tokens}

    @app.get("/api/documents")
    def documents():
        return [{"name": d["file"], "title": d["title"], "url": d["url"], "words": d["words"]} for d in docs]

    @app.get("/api/index")
    def index(limit: int = 200):
        items = sorted(engine.df.items(), key=lambda x: (-x[1], x[0]))[:max(1, min(limit, 2000))]
        return {"terms": [{"term": t, "df": df} for t, df in items]}

    @app.post("/api/search")
    def search(req: SearchReq):
        q = req.query.strip()
        if not q:
            raise HTTPException(400, "Query is empty.")
        if req.mode not in ("keyword", "semantic", "hybrid"):
            raise HTTPException(400, "mode must be keyword, semantic or hybrid.")
        top_k = max(1, min(req.top_k, engine.N))
        try:
            if req.mode == "keyword":
                results = engine.search_keyword(q, top_k)
            else:
                with sem_lock:
                    results = run_search(engine, sem, q, req.mode, top_k)
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        return {"count": len(results), "method": method_label(engine, req.mode), "results": results}

    @app.post("/api/boolean")
    def boolean(req: BoolReq):
        try:
            ids = boolean_search(req.query, engine.inverted, engine.N, engine.pre)
        except BooleanQueryError as e:
            raise HTTPException(400, str(e))
        return {
            "count": len(ids),
            "results": [{"title": docs[i]["title"], "document": f"{docs[i]['file']}  |  {docs[i]['url']}"} for i in ids],
        }

    return app