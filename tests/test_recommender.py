import pytest
import numpy as np
import pandas as pd
from src.recommender import Recommender

@pytest.fixture
def dummy_data():
    """Provides a small dummy dataset and matrices for unit testing."""
    df = pd.DataFrame({
        "movie_id": [101, 102, 103, 104],
        "title": ["Space Wars", "Ocean Adventure", "Space Wars II", "Comedy Nights"],
        "original_title": ["Space Wars", "Ocean Adventure", "Space Wars II", "Comedy Nights"],
        "release_date": ["1977-05-25", "2003-07-09", "1980-05-21", "2010-01-01"],
        "vote_average": [8.5, 7.5, 8.8, 4.0],
        "vote_count": [1000, 800, 1200, 50],
        "runtime": [120, 140, 125, 90],
        "genres": [["Action", "Sci-Fi"], ["Adventure", "Fantasy"], ["Action", "Sci-Fi"], ["Comedy"]],
        "keywords": [["space", "alien"], ["pirate", "ocean"], ["space", "sequel"], ["funny"]],
        "cast": [["Mark", "Harrison"], ["Johnny", "Orlando"], ["Mark", "Carrie"], ["Kevin"]],
        "director": [["George"], ["Gore"], ["Irvin"], ["Todd"]]
    })
    
    # We must build the "label" logic exactly like _load_movies
    df["year"] = pd.to_datetime(df["release_date"]).dt.year
    df["label"] = df["title"] + df["year"].map(lambda y: f" ({int(y)})")

    # Mock TF-IDF matrix (Space Wars and Space Wars II are similar)
    sim_tfidf = np.array([
        [1.0, 0.0, 0.8, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.8, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=np.float32)

    # Mock Semantic matrix (Maybe Ocean Adventure is slightly similar to Space Wars semantically)
    sim_semantic = np.array([
        [1.0, 0.2, 0.9, 0.0],
        [0.2, 1.0, 0.1, 0.0],
        [0.9, 0.1, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=np.float32)

    return df, sim_tfidf, sim_semantic

@pytest.fixture
def recommender(dummy_data):
    df, tfidf, sem = dummy_data
    return Recommender(df, tfidf, sem)

def test_initialization(recommender):
    """Test Recommender parses sets and lookups correctly on init."""
    assert len(recommender.labels) == 4
    assert "Space Wars (1977)" in recommender.label_to_idx
    assert recommender.all_genres == ["Action", "Adventure", "Comedy", "Fantasy", "Sci-Fi"]

def test_explain(recommender):
    """Test generating explanations for shared metadata."""
    reasons = recommender.explain(0, 2)  # Space Wars vs Space Wars II
    assert any("Cast: Mark" in r for r in reasons)
    assert any("Action, Sci-Fi" in r for r in reasons)
    assert any("#space" in r for r in reasons)

def test_recommend_hybrid(recommender):
    """Test the hybrid calculation math."""
    # For movie 0, recommend top 1 using alpha = 0.5
    res = recommender.recommend(0, k=1, mode="Hybrid", alpha=0.5)
    
    assert len(res) == 1
    assert res[0]["idx"] == 2 # Space Wars II
    
    # TF-IDF for 0 vs 2 is 0.8. Semantic is 0.9.
    # Hybrid = (0.5 * 0.9) + (0.5 * 0.8) = 0.45 + 0.40 = 0.85
    assert np.isclose(res[0]["score"], 0.85)

def test_zero_similarity_movies_are_not_recommended(recommender):
    # Hybrid scores for movie 0: idx1 = 0.10, idx2 = 0.85, idx3 = 0.0 (dropped)
    res = recommender.recommend(0, k=10)
    assert [r["idx"] for r in res] == [2, 1]

def test_recommend_filters(recommender):
    # Movie 3 is unrelated to everything, so after the self/rating masks nothing scores > 0
    assert recommender.recommend(3, k=2, min_rating=5.0) == []

    # Genre filter keeps only matching movies that also have a positive score
    assert [r["idx"] for r in recommender.recommend(0, k=3, genres=["Action"])] == [2]
    assert [r["idx"] for r in recommender.recommend(0, k=3, genres=["Adventure"])] == [1]

    # Comedy Nights is the only Comedy, but its similarity to movie 0 is 0, so it is excluded
    assert recommender.recommend(0, k=2, genres=["Comedy"]) == []

def test_min_rating_excludes_low_rated(recommender):
    # Movie 1 (rating 7.5) has a positive score, so it is removed by the rating filter alone
    assert [r["idx"] for r in recommender.recommend(0, k=3, min_rating=8.0)] == [2]
    # Lowering the threshold brings it back, so the filter isn't over-aggressive
    assert [r["idx"] for r in recommender.recommend(0, k=3, min_rating=7.0)] == [2, 1]

def test_filter_matching_nothing_returns_empty(recommender):
    assert recommender.recommend(0, k=3, genres=["Western"]) == []