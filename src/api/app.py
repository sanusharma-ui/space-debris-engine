import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.runs import router as runs_router
from src.api.routes.ai import router as ai_router
from src.api.routes.space import router as space_router

app = FastAPI(title="Space Debris Engine & Space Lab API", version="0.4")

_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
)
_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
_allow_all = "*" in _origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _allow_all else _origins,
    allow_credentials=not _allow_all,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True, "version": app.version}


# /simulate/*
app.include_router(runs_router, prefix="/simulate", tags=["simulate"])

# /space/*
app.include_router(space_router, prefix="/space", tags=["space"])

# /ai/*
app.include_router(ai_router, prefix="/ai", tags=["ai"])
