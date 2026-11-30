import pandas as pd 

df1 = pd.read_csv('data/processed/hart_voting_fixed.csv')
df2 = pd.read_csv('data/processed/team_standings.csv')

# Merge using both matching columns
c1 = pd.merge(
    df1,
    df2[['season', 'team_id', 'made_playoffs', 'games', 
         'points', 'points_pct', 'team_rank']],
    on=['season', 'team_id'],
    how='left'
)

# Save the result
c1.to_csv("data/processed/merged_data.csv", index=False)