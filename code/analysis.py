import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# Analysis for the research question:
#   Do Hart voters reward individual production or team success?
# 1. Ablation: train the random forest on different feature groups and compare
# 2. Error analysis: look at the test seasons the model got wrong
# Uses the best random forest settings found in model.py.

df = pd.read_csv("data/processed/clean_data.csv")
os.makedirs("figures", exist_ok=True)

individual = ["goals", "assists", "player_points", "plus_minus",
              "ops", "dps", "gps", "ps",
              "wins_goalie", "goals_against_avg", "save_pct", "is_goalie"]
team = ["points_pct", "made_playoffs"]
# Point shares (ops, dps, gps, ps) are partly built from team goals,
# so we also test individual stats WITHOUT them ("box score only").
box_score = [f for f in individual if f not in ["ops", "dps", "gps", "ps"]]

feature_sets = {
    "Individual + team": individual + team,
    "Individual only": individual,
    "Box score only": box_score,
    "Team only": team,
}
target = "pct_of_vote"

train = df[df["season"] <= 2019]
test = df[df["season"] >= 2020]


def make_model():
    return RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42)


def winners_correct(data, preds):
    """Count seasons where the highest prediction was the actual winner."""
    d = data[["season", "won"]].copy()
    d["pred"] = preds
    picks = d.loc[d.groupby("season")["pred"].idxmax()]
    return int(picks["won"].sum())


def leave_one_season_out(features):
    """On the training years: hold out each season once, train on the rest.
    Gives 29 'test' seasons instead of 7, so the result is less noisy."""
    correct = 0
    for season in train["season"].unique():
        fit_part = train[train["season"] != season]
        held_out = train[train["season"] == season]
        model = make_model().fit(fit_part[features], fit_part[target])
        correct += winners_correct(held_out, model.predict(held_out[features]))
    return correct


# ---------- 1. Ablation ----------
rows = []
for name, feats in feature_sets.items():
    model = make_model().fit(train[feats], train[target])
    rows.append({
        "features": name,
        "test_correct (of 7)": winners_correct(test, model.predict(test[feats])),
        "loso_correct (of 29)": leave_one_season_out(feats),
    })
ablation = pd.DataFrame(rows)
print("ABLATION (random forest)")
print(ablation.to_string(index=False))
ablation.to_csv("data/processed/ablation_results.csv", index=False)

# Bar chart of the ablation (as % of seasons correct so both bars compare)
plot = ablation.set_index("features")
plot = pd.DataFrame({
    "Test 2020-2026": plot["test_correct (of 7)"] / 7 * 100,
    "Leave-one-season-out 1990-2019": plot["loso_correct (of 29)"] / 29 * 100,
})
ax = plot.plot.bar(rot=0, figsize=(8, 4.5), color=["#4C72B0", "#A0A0A0"])
ax.set_ylabel("% of seasons winner picked correctly")
ax.set_xlabel("")
ax.set_ylim(0, 100)
ax.set_title("Which stats predict the Hart winner?")
plt.tight_layout()
plt.savefig("figures/ablation.png", dpi=200)
plt.close()

# ---------- 2. Feature importance chart (full model) ----------
full = individual + team
model = make_model().fit(train[full], train[target])
imp = pd.Series(model.feature_importances_, index=full).sort_values()
ax = imp.plot.barh(figsize=(7, 5), color="#4C72B0")
ax.set_xlabel("Random forest feature importance")
ax.set_title("What the model relies on")
plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=200)
plt.close()

# ---------- 3. Error analysis ----------
# For each test season: where did the model rank the real winner,
# and who did it pick instead?
t = test.copy()
t["pred"] = model.predict(t[full])
t["pred_rank"] = t.groupby("season")["pred"].rank(ascending=False).astype(int)

show = ["season", "player", "pos", "player_points", "ps", "points_pct",
        "pct_of_vote", "pred", "pred_rank"]
print("\nERROR ANALYSIS: seasons the model got wrong")
for season, s in t.groupby("season"):
    winner = s[s["won"] == 1].iloc[0]
    if winner["pred_rank"] == 1:
        continue
    print(f"\n{season}: actual winner {winner['player']} was ranked #{winner['pred_rank']}")
    print(s.sort_values("pred", ascending=False)[show].head(3)
           .round(3).to_string(index=False))
    print("  actual winner:")
    print(s[s["won"] == 1][show].round(3).to_string(index=False, header=False))

print("\nSaved: data/processed/ablation_results.csv, figures/ablation.png, "
      "figures/feature_importance.png")

#written with help of cluade

