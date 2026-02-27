import pytest
import pandas as pd
from src.features.nba_features import calculate_net_rating
from src.models.nba_model import NBAWinProbModel

@pytest.fixture
def mock_nba_standings():
    data = {
        'TeamName': ['TeamA', 'TeamB', 'TeamC'],
        'WINS': [50, 40, 30],
        'LOSSES': [32, 42, 52],
        'PointsPG': [115.0, 110.0, 105.0],
        'OppPointsPG': [110.0, 110.0, 115.0],
        'DiffPointsPG': [5.0, 0.0, -10.0]
    }
    return pd.DataFrame(data)

def test_calculate_net_rating(mock_nba_standings):
    metrics = calculate_net_rating(mock_nba_standings)
    assert 'TeamName' in metrics.columns
    assert 'NetRatingProxy' in metrics.columns

    # Check TeamA
    team_a = metrics[metrics['TeamName'] == 'TeamA'].iloc[0]
    assert team_a['NetRatingProxy'] == 5.0

def test_nba_model_prediction(mock_nba_standings):
    metrics = calculate_net_rating(mock_nba_standings)
    model = NBAWinProbModel()

    # TeamA (Home, +5) vs TeamB (Away, 0)
    # Net Diff = 5 - 0 + 3 (Home Adv) = 8
    # 8 / 13.5 (std dev) is positive Z score
    # Win prob should be > 0.5

    prob = model.predict_game('TeamA', 'TeamB', metrics)
    assert prob > 0.5

    # TeamC (Home, -10) vs TeamA (Away, +5)
    # Net Diff = -10 - 5 + 3 = -12
    # Win prob should be low (< 0.5)

    prob_loss = model.predict_game('TeamC', 'TeamA', metrics)
    assert prob_loss < 0.5
