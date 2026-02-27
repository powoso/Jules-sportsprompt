import pandas as pd
import numpy as np
from scipy.stats import norm

class NBAWinProbModel:
    def __init__(self):
        # A simple linear model coefficient for Net Rating difference to Win %
        # Historically, ~3 points of net rating diff corresponds to significant win probability shift.
        # This is a heuristic model for demonstration without full game logs to train on right now.
        # Alternatively, we can treat the Net Rating difference as a Z-score predictor.
        pass

    def predict_game(self, home_team, away_team, team_metrics):
        """
        Predict win probability for the home team.

        Args:
            home_team (str): Name of home team
            away_team (str): Name of away team
            team_metrics (pandas.DataFrame): DataFrame containing 'TeamName' and 'NetRatingProxy'

        Returns:
            float: Win probability for home team
        """
        try:
            home_stats = team_metrics[team_metrics['TeamName'] == home_team].iloc[0]
            away_stats = team_metrics[team_metrics['TeamName'] == away_team].iloc[0]
        except IndexError:
            raise ValueError(f"Team not found in metrics. Check team names: {home_team}, {away_team}")

        # Simple heuristic: Home Court Advantage is worth ~3 points in Net Rating terms (or 3 points spread)
        # Net Rating Proxy is Point Diff per Game.

        home_adv = 3.0
        net_diff = home_stats['NetRatingProxy'] - away_stats['NetRatingProxy'] + home_adv

        # Convert point differential expectation to win probability
        # Using a logistic function or a standard deviation approach.
        # Standard deviation of NBA game margins is roughly 12-14 points.
        std_dev = 13.5

        # Win Prob = Probability that Margin > 0
        # Margin is distributed N(net_diff, std_dev)
        # Z = (0 - net_diff) / std_dev
        # Prob(Margin > 0) = 1 - CDF(Z) = CDF(-Z) = CDF(net_diff / std_dev)

        win_prob = norm.cdf(net_diff / std_dev)

        return win_prob

if __name__ == "__main__":
    # Integration test
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.data.nba_loader import load_nba_games
    from src.features.nba_features import calculate_net_rating

    try:
        data = load_nba_games('2022-23')
        metrics = calculate_net_rating(data)

        model = NBAWinProbModel()

        # Test Prediction: Celtics (Home) vs Heat (Away) - 2023 ECF
        home = 'Celtics'
        away = 'Heat'
        prob = model.predict_game(home, away, metrics)

        print(f"Win Probability for {home} vs {away}: {prob:.2%}")

    except Exception as e:
        print(f"Error in NBA model pipeline: {e}")
