import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

class NFLWinProbModel:
    def __init__(self):
        self.model = LogisticRegression()
        self.trained = False

    def prepare_training_data(self, pbp_data, team_metrics):
        """
        Prepare features and target for training.
        Target: Home Team Win (1) or Loss (0).
        Features: (Home Off EPA - Away Def EPA) + (Home Def EPA - Away Off EPA) + Home Field Adv
        """
        # Get game outcomes
        games = pbp_data[['game_id', 'home_team', 'away_team', 'home_score', 'away_score']].drop_duplicates()
        games['home_win'] = (games['home_score'] > games['away_score']).astype(int)

        # Merge metrics
        games = games.merge(team_metrics, left_on='home_team', right_on='team', suffixes=('', '_home'))
        games = games.merge(team_metrics, left_on='away_team', right_on='team', suffixes=('_home', '_away'))

        # Simple feature: Net EPA difference
        # (Home Off - Away Def) + (Home Def - Away Off) -> better view of matchup
        # Actually standard Net EPA: (Home Off - Home Def) - (Away Off - Away Def) might be simpler
        # Let's try: Diff in Off EPA and Diff in Def EPA

        games['off_diff'] = games['off_epa_per_play_home'] - games['off_epa_per_play_away']
        games['def_diff'] = games['def_epa_per_play_home'] - games['def_epa_per_play_away']

        features = games[['off_diff', 'def_diff']]
        target = games['home_win']

        return features, target

    def train(self, pbp_data, team_metrics):
        print("Training NFL Win Probability Model...")
        X, y = self.prepare_training_data(pbp_data, team_metrics)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        self.model.fit(X_train, y_train)
        self.trained = True

        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"Model Accuracy: {acc:.3f}")

    def predict_game(self, home_team, away_team, team_metrics):
        if not self.trained:
            raise ValueError("Model not trained!")

        home_stats = team_metrics[team_metrics['team'] == home_team].iloc[0]
        away_stats = team_metrics[team_metrics['team'] == away_team].iloc[0]

        off_diff = home_stats['off_epa_per_play'] - away_stats['off_epa_per_play']
        def_diff = home_stats['def_epa_per_play'] - away_stats['def_epa_per_play']

        features = pd.DataFrame([[off_diff, def_diff]], columns=['off_diff', 'def_diff'])
        prob = self.model.predict_proba(features)[0][1]

        return prob

if __name__ == "__main__":
    # Integration test
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.data.nfl_loader import load_nfl_pbp_data
    from src.features.nfl_features import calculate_epa_metrics

    try:
        data = load_nfl_pbp_data([2022])
        metrics = calculate_epa_metrics(data)

        model = NFLWinProbModel()
        model.train(data, metrics)

        # Test Prediction: KC (Home) vs PHI (Away) - Super Bowl LVII (neutral site really but for demo)
        prob = model.predict_game('KC', 'PHI', metrics)
        print(f"Win Probability for KC vs PHI: {prob:.2%}")

    except Exception as e:
        print(f"Error in model pipeline: {e}")
