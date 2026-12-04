import pandas as pd

# Cleaning our dataset
# Input:  data/processed/merged_data.csv  (output of merge.py)
# Output: data/processed/clean_data.csv

df = pd.read_csv("data/processed/merged_data.csv")

# 1. Rename confusing columns left over from the merge
#    (both files had a "points" column, so pandas added _x and _y)
df = df.rename(columns={
    "points_x": "player_points",
    "points_y": "team_points",
    "games": "team_games",
})

# 2. Fill blanks that really mean zero
#    - fourth/fifth: ballots only had 3 spots from 1990-1995, so no 4th/5th votes
#    - goalie stats: skaters don't have wins, save %, etc.
#    - plus_minus: missing for 4 goalies in 2014
zero_cols = ["fourth", "fifth",
             "wins_goalie", "losses_goalie", "ties_goalie",
             "goals_against_avg", "save_pct",
             "plus_minus"]
df[zero_cols] = df[zero_cols].fillna(0)

# 3. Add simple helper columns
df["is_goalie"] = (df["pos"] == "G").astype(int)   # 1 = goalie, 0 = skater
df["won"] = (df["place"] == 1).astype(int)          # 1 = won the Hart that season

# 4. Quick checks (the script stops with an error if any fail)
assert df.isna().sum().sum() == 0, "there are still missing values"
assert df["won"].sum() == df["season"].nunique(), "should be exactly 1 winner per season"
assert not df.duplicated(subset=["season", "player_id"]).any(), "duplicate player-seasons"

df.to_csv("data/processed/clean_data.csv", index=False)
print("Saved clean_data.csv:", df.shape[0], "rows,", df.shape[1], "columns")

#written with help of claude 