"""Train the v2 model (heroes + team Elo) on data/drafts.csv and save it to model.pkl.

Features for each game:
  - one column per hero: +1 if blue picked it, -1 if red picked it
  - team strength: (blue Elo - red Elo) / 400, using only results from before that game
  - a "blue side" column
Every game is also added mirrored (teams swapped, label flipped).

See experiment.py for how v1 and v2 compare on held-out games.

    .venv/bin/python train.py
"""
import os, pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GroupKFold
from features import B, R, load, elo

HERE = os.path.dirname(os.path.abspath(__file__))
K, CARRY = 32, 0.75  # Elo settings, picked in experiment.py on early games only


def featurize(df, heroes, elo_diff):
    idx = {h: i for i, h in enumerate(heroes)}
    X = np.zeros((len(df), len(heroes) + 2))
    X[:, -2] = elo_diff
    X[:, -1] = 1.0  # blue side
    for r, g in enumerate(df[B + R].itertuples(index=False)):
        for h in g[:5]: X[r, idx[h]] += 1
        for h in g[5:]: X[r, idx[h]] -= 1
    return X


def mirrored(X, y):
    Xm = -X.copy()
    Xm[:, -1] = -1.0
    return np.vstack([X, Xm]), np.concatenate([y, 1 - y])


def main():
    df = load(os.path.join(HERE, "data", "drafts.csv"))
    heroes = sorted(set(df[B + R].values.ravel()))
    pb, pr, ratings = elo(df, K, CARRY)
    X, y = mirrored(featurize(df, heroes, (pb - pr) / 400), df.blue_win.values)
    print(f"{len(df)} games, {len(heroes)} heroes, {len(ratings)} teams")

    groups = np.concatenate([np.arange(len(df))] * 2)  # a game and its mirror stay in the same fold
    best = max([0.03, 0.1, 0.3, 1.0], key=lambda C: cross_val_score(
        LogisticRegression(C=C, max_iter=5000), X, y, cv=GroupKFold(5), groups=groups).mean())
    model = LogisticRegression(C=best, max_iter=5000).fit(X, y)
    print(f"regularization C={best}, Elo weight {model.coef_[0][-2]:.2f}")

    # current ratings of teams that played the latest season
    latest = df[df.season == df.season.max()]
    now = {}
    for lg, g in latest.groupby("league"):
        for t in sorted(set(g.blue_team) | set(g.red_team)):
            now[t] = (lg, round(ratings[t]))
    print("\ntop teams right now:")
    for t, (lg, r) in sorted(now.items(), key=lambda kv: -kv[1][1])[:8]:
        print(f"  {r}  {t} ({lg})")

    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump({"model": model, "heroes": heroes, "teams": now, "games": len(df)}, f)
    print("\nsaved model.pkl")


if __name__ == "__main__":
    main()
