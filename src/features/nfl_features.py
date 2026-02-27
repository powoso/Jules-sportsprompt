import pandas as pd

def calculate_epa_metrics(pbp_data):
    """
    Calculate team-level EPA metrics (offensive and defensive).

    Args:
        pbp_data (pandas.DataFrame): Play-by-play data

    Returns:
        pandas.DataFrame: Aggregated EPA metrics per team
    """
    print("Calculating EPA metrics...")

    # Filter for relevant plays (pass or run) and where EPA is not null
    # Using 'play_type' which is typically 'pass' or 'run'
    relevant_plays = pbp_data[
        (pbp_data['play_type'].isin(['pass', 'run'])) &
        (pbp_data['epa'].notna())
    ].copy()

    # Calculate Offensive EPA
    off_epa = relevant_plays.groupby('posteam')['epa'].mean().reset_index()
    off_epa.columns = ['team', 'off_epa_per_play']

    # Calculate Defensive EPA
    def_epa = relevant_plays.groupby('defteam')['epa'].mean().reset_index()
    def_epa.columns = ['team', 'def_epa_per_play']

    # Merge
    team_epa = pd.merge(off_epa, def_epa, on='team')

    return team_epa

if __name__ == "__main__":
    # Integration test
    import sys
    import os

    # Add src to path to import loader
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.data.nfl_loader import load_nfl_pbp_data

    try:
        data = load_nfl_pbp_data([2022])
        metrics = calculate_epa_metrics(data)
        print("Team EPA Metrics (Top 5):")
        print(metrics.sort_values('off_epa_per_play', ascending=False).head())
    except Exception as e:
        print(f"Error calculating features: {e}")
