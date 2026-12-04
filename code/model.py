import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold

# Predict each player's share of the Hart vote (pct_of_vote).
# The player with the highest prediction in a season is our pick for the winner.

df = pd.read_csv("data/processed/clean_data.csv")

# ---------- Features ----------
# Individual stats (skaters + goalies) and team stats.
# Left out on purpose:
#   - voting columns (place, votes, first..fifth, won): they ARE the answer (leakage)
#   - player, team_id, pos: text labels (is_goalie covers position)
#   - team_points, team_rank: depend on schedule length / league size, points_pct is fairer
individual = ["goals", "assists", "player_points", "plus_minus",
              "ops", "dps", "gps", "ps",
              "wins_goalie", "goals_against_avg", "save_pct", "is_goalie"]
team = ["points_pct", "made_playoffs"]
features = individual + team
target = "pct_of_vote"

# ---------- Split by season ----------
train = df[df["season"] <= 2019]
test = df[df["season"] >= 2020]
X_train, y_train = train[features], train[target]
X_test = test[features]
print(f"Train: {train['season'].nunique()} seasons, {len(train)} players")
print(f"Test:  {test['season'].nunique()} seasons, {len(test)} players\n")


def season_picks(data, scores):
    """For each season, return the player with the highest score."""
    d = data[["season", "player", "won"]].copy()
    d["score"] = scores
    return d.loc[d.groupby("season")["score"].idxmax()]


def report(name, picks):
    correct = picks["won"].sum()
    print(f"{name}: {correct}/{len(picks)} winners correct")
    return correct


# ---------- Baseline: most points wins ----------
results = {}
base_picks = season_picks(test, test["player_points"].values)
results["Baseline (most points)"] = report("Baseline (most points)", base_picks)

# ---------- Tuning setup ----------
# Cross-validation on the TRAINING seasons only, grouping by season so a
# season is never split between the training and validation folds.
cv = GroupKFold(n_splits=5)
groups = train["season"]

# ---------- Model 1: Ridge regression (with standardization) ----------
# The Pipeline fits the scaler on training folds only, so no test info leaks in.
ridge = Pipeline([
    ("scale", StandardScaler()),
    ("model", Ridge()),
])
ridge_search = GridSearchCV(ridge, {"model__alpha": [0.1, 1, 10, 100]},
                            cv=cv, scoring="neg_mean_absolute_error")
ridge_search.fit(X_train, y_train, groups=groups)
print("\nRidge best settings:", ridge_search.best_params_)
ridge_picks = season_picks(test, ridge_search.predict(X_test))
results["Ridge regression"] = report("Ridge regression", ridge_picks)

# ---------- Model 2: Random forest (no scaling needed) ----------
rf_search = GridSearchCV(RandomForestRegressor(random_state=42),
                         {"n_estimators": [100, 300],
                          "max_depth": [3, 5, None]},
                         cv=cv, scoring="neg_mean_absolute_error")
rf_search.fit(X_train, y_train, groups=groups)
print("\nRandom forest best settings:", rf_search.best_params_)
rf_picks = season_picks(test, rf_search.predict(X_test))
results["Random forest"] = report("Random forest", rf_picks)

# ---------- Season-by-season table ----------
table = pd.DataFrame({
    "season": base_picks["season"].values,
    "actual_winner": test[test["won"] == 1].sort_values("season")["player"].values,
    "baseline_pick": base_picks["player"].values,
    "ridge_pick": ridge_picks["player"].values,
    "rf_pick": rf_picks["player"].values,
})
print("\n", table.to_string(index=False))
table.to_csv("data/processed/test_predictions.csv", index=False)

# ---------- Which features matter? ----------
coefs = pd.Series(ridge_search.best_estimator_["model"].coef_, index=features)
print("\nRidge coefficients (standardized, bigger = more vote share):")
print(coefs.sort_values(ascending=False).round(2).to_string())

importances = pd.Series(rf_search.best_estimator_.feature_importances_, index=features)
print("\nRandom forest feature importance:")
print(importances.sort_values(ascending=False).round(3).to_string())

#written with help of claude
