"""HTTP API для поиска фильмов и подбора рекомендаций."""

from os import getenv
from pathlib import Path
from typing import (
    Annotated,
    Literal,
)

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
)

from app import search as search_movies
from movie_assistant.schemas import MovieInfo
from movie_assistant.selection import (
    Library,
    load_library,
)


class Member(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    liked: list[StrictInt] = Field(default_factory=list)
    excluded: list[StrictInt] = Field(default_factory=list)
    genres: list[StrictStr] = Field(default_factory=list)
    blocked_genres: list[StrictStr] = Field(default_factory=list)
    min_year: StrictInt | None = None
    max_year: StrictInt | None = None


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    members: list[Member] = Field(
        min_length=1,
        max_length=8,
    )

    rule: Literal["mean", "maximin"] = "mean"


folder = getenv("MOVIE_ASSISTANT_DATA")
library: Library = load_library(folder=Path(folder) if folder else None)

app = FastAPI(
    title="Movie Assistant",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, str]:

    return {"status": "ok"}


@app.get("/movies/search")
def search_endpoint(
        request: Request,
        q: Annotated[
            str,
            Query(
                min_length=1,
                strict=True,
            ),
        ]
) -> list[MovieInfo]:

    if (
        set(request.query_params) != {"q"} or
        len(request.query_params.getlist("q")) != 1
    ):
        raise HTTPException(
            status_code=422,
            detail="Укажите ровно один параметр q",
        )

    if not q.strip():
        raise HTTPException(
            status_code=422,
            detail="Поисковый запрос не должен быть пустым",
        )

    return search_movies(
        library,
        q,
    )


@app.post("/recommendations")
def recommendations(
        request: RecommendationRequest
) -> list[dict]:

    members = [
        member.model_dump()
        for member in request.members
    ]

    try:
        return library.recommend(
            members=members,
            rule=request.rule,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error
