from typing import (
    Optional,
    TypedDict,
)


class MovieInfo(TypedDict):
    movie_id: int
    title: str
    year: Optional[int]
    genres: list[str]


class MovieRatings(TypedDict):
    movie_id: int
    rating: float
    timestamp: int
