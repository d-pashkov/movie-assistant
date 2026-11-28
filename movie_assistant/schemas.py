from collections.abc import Mapping
from typing import (
    NamedTuple,
    NewType,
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


class RatingsWithUserId(MovieRatings):
    user_id: int


class UserRatings(TypedDict):
    ratings: list[RatingsWithUserId]
    rated_movie_ids: set[int]
    high_rated_movie_ids: set[int]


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


class RatingCounts(NamedTuple):
    movie_high_ratings_count: int
    movie_ratings_count: int


MovieCounts = Mapping[int, tuple[int, int]]


class RatingTotals(NamedTuple):
    ratings_count: int
    high_ratings_count: int


class RatingMseReportRow(TypedDict):
    group: str
    rating_count: int
    global_mse: Optional[float]
    local_mse: Optional[float]


class RatingBrierReportRow(TypedDict):
    group: str
    rating_count: int
    global_brier: Optional[float]
    movie_brier: Optional[float]
    smoothed_brier: Optional[float]


class TrainingSummary(TypedDict):
    train_rating_count: int
    train_high_rating_count: int
    global_high_rating_probability: float


class ValidationSummary(TypedDict):
    training_rating_count: int
    validation_rating_count: int
    test_rating_count: int
    validation_brier_by_m: dict[float, Optional[float]]
    best_m: Optional[float]


class RatingExperiment(TypedDict):
    training: TrainingSummary
    selection: ValidationSummary
    brier: list[RatingBrierReportRow]
    mse: list[RatingMseReportRow]


class UserRecommendationResult(TypedDict):
    recommendations: list[int]
    targets_count: int
    hits_count: int
    recall: Optional[float]
    ndcg: Optional[float]


class RecommendationData(NamedTuple):
    movie_popularity: dict[int, int]
    rated_movies_by_user: dict[int, set[int]]
    future_high_rated_movies_by_user: dict[int, set[int]]


class RecommendationExperiment(TypedDict):
    users: dict[int, UserRecommendationResult]
    evaluated_users_count: int
    total_targets_before_filtering: int
    total_targets_count: int
    total_hits_count: int
    mean_recall: Optional[float]
    mean_ndcg: Optional[float]


class KnnIndex(TypedDict):
    users_by_movie: dict[int, set[int]]
    movies_by_user: dict[int, set[int]]


class CandidateScore(TypedDict):
    contributions: dict[int, float]
    score: float


NeighborsByMovie = dict[int, list[tuple[int, float]]]


class KnnDetails(TypedDict):
    rated_count: int
    liked_count: int
    candidates_count: int
    personal_count: int
    leaders: dict[int, CandidateScore]


class KnnExperiment(TypedDict):
    report: RecommendationExperiment
    details: dict[int, KnnDetails]


class GroupMetrics(TypedDict):
    users_count: int
    evaluated_users_count: int
    total_hits_count: int
    mean_recall: float | None
    mean_ndcg: float | None
    fill_rate: float | None
    personal_rate: float | None


class ModelResult(TypedDict):
    report: RecommendationExperiment
    groups: dict[str, GroupMetrics]


class PeriodComparison(TypedDict):
    popularity: ModelResult
    knn_by_k: dict[int, ModelResult]


class PeriodSummary(TypedDict):
    targets_before_filtering: int
    targets_count: int
    models: dict[str, dict[str, GroupMetrics]]
    users_with_hits: dict[str, int]
    ndcg_changes: dict[str, dict[str, int]]


class MetricDifference(TypedDict):
    mean_difference: float
    interval_95: list[float] | None


class PairedIntervals(TypedDict):
    users_count: int
    ndcg: MetricDifference | None
    recall: MetricDifference | None


MovieLensId = NewType(
    "MovieLensId",
    int,
)

TmdbId = NewType(
    "TmdbId",
    int,
)


class MovieLink(NamedTuple):
    movie_id: MovieLensId
    tmdb_id: TmdbId | None


class MovieIdIndex(NamedTuple):
    movie_id_by_tmdb_id: dict[TmdbId, MovieLensId]
    conflicting_tmdb_ids: set[TmdbId]
