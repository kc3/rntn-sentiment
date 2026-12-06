"""FastAPI app: ``POST /api/predict`` plus the static D3 demo page."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rntn_sentiment import __version__
from rntn_sentiment.service import SentimentService

STATIC_DIR = Path(__file__).parent / "static"
MAX_CHARS = 1000

log = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    text: str = Field(
        min_length=1, max_length=MAX_CHARS, examples=["Effective but too-tepid biopic."]
    )


class PredictResponse(BaseModel):
    label: int = Field(description="0 = very negative ... 4 = very positive")
    label_name: str
    probabilities: list[float]
    tree: dict[str, Any]
    tokens: list[str]
    unknown_tokens: list[str]
    parser: str


def create_app(service: SentimentService | None = None, serve_static: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "service", None) is None:
            app.state.service = SentimentService.from_env()
            log.info("model and %s parser loaded", app.state.service.parser.name)
        yield

    app = FastAPI(
        title="RNTN Sentiment",
        version=__version__,
        description="Fine-grained (5-class) sentiment with a Recursive Neural Tensor Network.",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.service = service

    def get_service(request: Request) -> SentimentService:
        svc: SentimentService | None = request.app.state.service
        if svc is None:  # lifespan not run (e.g. some Lambda adapters); load lazily
            svc = request.app.state.service = SentimentService.from_env()
        return svc

    @app.get("/api/health")
    def health(request: Request) -> dict[str, str]:
        svc = get_service(request)
        return {"status": "ok", "version": __version__, "parser": svc.parser.name}

    @app.post("/api/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> dict[str, Any]:
        try:
            return get_service(request).predict(body.text)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    if serve_static:
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app
