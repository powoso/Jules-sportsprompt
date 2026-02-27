import argparse
import sys
import pandas as pd
from src.data.nfl_loader import load_nfl_pbp_data
from src.features.nfl_features import calculate_epa_metrics
from src.models.nfl_model import NFLWinProbModel
from src.data.nba_loader import load_nba_games
from src.features.nba_features import calculate_net_rating
from src.models.nba_model import NBAWinProbModel

def main():
    parser = argparse.ArgumentParser(description="Sports Prediction Market System")
    parser.add_argument('--sport', type=str, required=True, choices=['nfl', 'nba'], help='Sport to predict')
    parser.add_argument('--home', type=str, required=True, help='Home Team Abbreviation/Name')
    parser.add_argument('--away', type=str, required=True, help='Away Team Abbreviation/Name')
    parser.add_argument('--season', type=str, default=None, help='Season (e.g., 2022 for NFL, 2022-23 for NBA)')

    args = parser.parse_args()

    if args.sport == 'nfl':
        if not args.season:
            season = [2022]
        else:
            season = [int(args.season)]

        print(f"Running NFL Prediction for {args.home} vs {args.away}...")
        try:
            # Load Data
            pbp = load_nfl_pbp_data(season)

            # Features
            metrics = calculate_epa_metrics(pbp)

            # Model
            model = NFLWinProbModel()
            model.train(pbp, metrics)

            # Predict
            prob = model.predict_game(args.home, args.away, metrics)
            print(f"\nPrediction: {args.home} Win Probability: {prob:.2%}")

        except Exception as e:
            print(f"Error in NFL pipeline: {e}")

    elif args.sport == 'nba':
        if not args.season:
            season = '2022-23'
        else:
            season = args.season

        print(f"Running NBA Prediction for {args.home} vs {args.away}...")
        try:
            # Load Data
            data = load_nba_games(season)

            # Features
            metrics = calculate_net_rating(data)

            # Model
            model = NBAWinProbModel()

            # Predict
            prob = model.predict_game(args.home, args.away, metrics)
            print(f"\nPrediction: {args.home} Win Probability: {prob:.2%}")

        except Exception as e:
            print(f"Error in NBA pipeline: {e}")

if __name__ == "__main__":
    main()
