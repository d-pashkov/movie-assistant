from typing import (
    NamedTuple,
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


class StatsByMovie(TypedDict):
    movie_ratings_count: int
    movie_high_ratings_count: int
    movie_ratings_sum: float
    movie_squared_ratings_sum: float
    movie_ratings_mean: float
    rating_threshold: float


class MovieWithRatings(MovieInfo):
    movie_ratings_count: int
    movie_ratings_mean: Optional[float]


class RatingTotals(NamedTuple):
    ratings_count: int
    high_ratings_count: int


class RatingMseReportRow(TypedDict):
    group: str
    rating_count: int
    global_mse: Optional[float]
    local_mse: Optional[float]
