import nfl_data_py as nfl

def load_nfl_pbp_data(years):
    """
    Load NFL play-by-play data for the specified years.

    Args:
        years (list): List of years to fetch data for (e.g., [2022, 2023])

    Returns:
        pandas.DataFrame: Play-by-play data
    """
    print(f"Fetching NFL play-by-play data for {years}...")
    pbp_data = nfl.import_pbp_data(years)
    return pbp_data

if __name__ == "__main__":
    # Test with a single season
    try:
        data = load_nfl_pbp_data([2022])
        print(f"Successfully loaded {len(data)} rows.")
        print(data[['game_id', 'home_team', 'away_team', 'posteam', 'defteam', 'epa']].head())
    except Exception as e:
        print(f"Error loading data: {e}")
