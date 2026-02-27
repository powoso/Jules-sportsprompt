from nba_api.stats.endpoints import leaguestandings

def load_nba_games(season):
    """
    Load NBA game data/standings for the specified season.

    Args:
        season (str): Season string (e.g., '2022-23')

    Returns:
        pandas.DataFrame: Team standings and advanced stats
    """
    print(f"Fetching NBA standings for {season}...")
    standings = leaguestandings.LeagueStandings(season=season)
    return standings.get_data_frames()[0]

if __name__ == "__main__":
    try:
        data = load_nba_games('2022-23')
        print(f"Successfully loaded {len(data)} rows.")
        # Adjusted column names based on inspection
        print(data[['TeamName', 'WINS', 'LOSSES', 'PointsPG', 'OppPointsPG']].head())
    except Exception as e:
        print(f"Error loading NBA data: {e}")
