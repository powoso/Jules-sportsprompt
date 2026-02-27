import pandas as pd
import pytest
from src.features.nfl_features import calculate_epa_metrics
from src.models.nfl_model import NFLWinProbModel

# Mock data
@pytest.fixture
def mock_pbp_data():
    data = {
        'game_id': ['2022_01_BUF_LA', '2022_01_BUF_LA', '2022_01_NO_ATL', '2022_01_NO_ATL'],
        'home_team': ['LA', 'LA', 'ATL', 'ATL'],
        'away_team': ['BUF', 'BUF', 'NO', 'NO'],
        'posteam': ['BUF', 'LA', 'NO', 'ATL'],
        'defteam': ['LA', 'BUF', 'ATL', 'NO'],
        'epa': [0.5, -0.2, 0.1, 0.3],
        'play_type': ['pass', 'run', 'pass', 'run'],
        'home_score': [10, 10, 26, 26],
        'away_score': [31, 31, 27, 27]
    }
    return pd.DataFrame(data)

def test_calculate_epa_metrics(mock_pbp_data):
    # Capture print output to avoid clutter, or just ignore
    metrics = calculate_epa_metrics(mock_pbp_data)

    # Check if teams are present
    teams = metrics['team'].tolist()
    assert 'BUF' in teams
    assert 'LA' in teams
    assert 'NO' in teams
    assert 'ATL' in teams

    # Check values for BUF
    # BUF Off EPA: one play, 0.5
    buf_stats = metrics[metrics['team'] == 'BUF'].iloc[0]
    assert buf_stats['off_epa_per_play'] == 0.5

    # BUF Def EPA: one play against LA (who had -0.2)
    # When BUF is defteam, posteam is LA, EPA is -0.2. So BUF def EPA is -0.2.
    # Check floating point almost equal
    assert abs(buf_stats['def_epa_per_play'] - (-0.2)) < 1e-6

def test_nfl_model_training(mock_pbp_data):
    metrics = calculate_epa_metrics(mock_pbp_data)
    model = NFLWinProbModel()

    # Testing prepare_training_data
    features, target = model.prepare_training_data(mock_pbp_data, metrics)

    # Should have 2 games
    assert len(features) == 2

    # Check feature columns
    assert 'off_diff' in features.columns
    assert 'def_diff' in features.columns

    # Check target (home_win)
    # Game 1: LA (Home, 10) vs BUF (Away, 31) -> Loss (0)
    # Game 2: ATL (Home, 26) vs NO (Away, 27) -> Loss (0)
    # Wait, 26 < 27 is Loss.

    assert target.iloc[0] == 0 # LA lost
    assert target.iloc[1] == 0 # ATL lost
