import pandas as pd

def calculate_net_rating(standings_data):
    """
    Calculate Net Rating (using Points Differential as a proxy if explicit NetRtg isn't available).
    The Leaguestandings endpoint provides DiffPointsPG which is close to Net Rating.

    Args:
        standings_data (pandas.DataFrame): Data from leaguestandings endpoint.

    Returns:
        pandas.DataFrame: Team name and Net Rating proxy.
    """
    print("Calculating Net Rating metrics...")

    df = standings_data.copy()

    # DiffPointsPG is Points Scored - Points Allowed per game.
    # Net Rating is usually per 100 possessions.
    # Without Pace data immediately available in this endpoint, DiffPointsPG is a strong correlate.

    df['NetRatingProxy'] = df['DiffPointsPG']

    return df[['TeamName', 'PointsPG', 'OppPointsPG', 'NetRatingProxy']]

if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.data.nba_loader import load_nba_games

    try:
        data = load_nba_games('2022-23')
        metrics = calculate_net_rating(data)
        print("NBA Team Metrics (Top 5):")
        print(metrics.sort_values('NetRatingProxy', ascending=False).head())
    except Exception as e:
        print(f"Error calculating features: {e}")
