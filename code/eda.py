import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('/Users/andrewowen/Downloads/Hart-Trophy-Prediction/Hart-Trophy-Prediction/data/processed/hart_voting_fixed.csv')


#c1: the place - idrk if this one is needed or matter although it does have the winner value in it 
#c2: player name - I think this is completley irrelevant but maybe keep because its the name???
#c3: age - keep because maybe there is more correlation than we think an interesting one
#c4: team_id - this is needed to get the team season data in for that player 
#c5: positon - I this irrev but maybe not when identifying goalie???
#c6: the # of votes that player got? - I think needs standerdize or irrev and we can just use pct 
#c7: pct of votes I think this could be TARGET COLUMN
#c8-12: first, 2nd, 3rd... - idrk what this is 
#c14-17: goals assists points, plus minus would a percent column like percent of points assists and % goals add any value?
#c18-22: goalie stats
#the rest are like point contributed not sure how this is calculated 


# Calculate correlation between numerical features
corr_matrix = df.corr(numeric_only=True)

# Create heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()