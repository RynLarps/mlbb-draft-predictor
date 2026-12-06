"""Train a draft -> winner model on data/drafts.csv and save it to model.pkl.

Features: one column per hero, +1 if blue picked it, -1 if red picked it.
Every game is also added mirrored (teams swapped, label flipped) so the
model learns hero strength rather than which side a team was on; a separate
"blue side" column keeps any real side advantage.

    .venv/bin/python train.py
"""
import os, pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import cross_val_score, GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
B = [f"blue_h{i}" for i in range(1, 6)]
R = [f"red_h{i}" for i in range(1, 6)]


def featurize(df, heroes):
    idx = {h: i for i, h in enumerate(heroes)}
    X = np.zeros((len(df), len(heroes) + 1))
    X[:, -1] = 1.0  # blue side
    for r, row in enumerate(df.itertuples(index=False)):
        d = row._asdict()
        for c in B:
            if d[c] in idx: X[r, idx[d[c]]] += 1
        for c in R:
            if d[c] in idx: X[r, idx[d[c]]] -= 1
    return X


def mirrored(X, y):
    Xm = -X.copy()
    Xm[:, -1] = -1.0  # same game seen from red side
    return np.vstack([X, Xm]), np.concatenate([y, 1 - y])


def main():
    df = pd.read_csv(os.path.join(HERE, "data", "drafts.csv"))
    heroes = sorted(set(df[B + R].values.ravel()))
    print(f"{len(df)} games, {len(heroes)} heroes")
    print(f"blue side won {df.blue_win.mean():.1%} of games")

    # hold out the most recent season's playoffs as a "future" test set
    latest = df.season.max()
    test_mask = (df.season == latest) & df.page.str.contains("Playoff")
    if test_mask.sum() < 30:
        test_mask = df.index >= int(len(df) * 0.85)
    train, test = df[~test_mask], df[test_mask]

    Xtr, ytr = mirrored(featurize(train, heroes), train.blue_win.values)
    Xte, yte = featurize(test, heroes), test.blue_win.values

    best = None
    for C in [0.03, 0.1, 0.3, 1.0]:
        m = LogisticRegression(C=C, max_iter=2000)
        groups = np.concatenate([np.arange(len(train))] * 2)  # keep a game and its mirror in the same fold
        cv = cross_val_score(m, Xtr, ytr, cv=GroupKFold(5), groups=groups)
        print(f"C={C:<5} cv accuracy {cv.mean():.1%}")
        if best is None or cv.mean() > best[0]:
            best = (cv.mean(), C)

    model = LogisticRegression(C=best[1], max_iter=2000).fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    print(f"\nheld-out test ({len(test)} games, {test.page.iloc[0] if len(test) else ''}...)")
    print(f"  model accuracy   {accuracy_score(yte, p > 0.5):.1%}   log loss {log_loss(yte, p, labels=[0,1]):.3f}")
    print(f"  always-blue      {max(yte.mean(), 1 - yte.mean()):.1%}  (baseline to beat)")

    # refit on everything for the saved model
    Xall, yall = mirrored(featurize(df, heroes), df.blue_win.values)
    model = LogisticRegression(C=best[1], max_iter=2000).fit(Xall, yall)
    w = pd.Series(model.coef_[0][:-1], index=heroes).sort_values()
    counts = pd.Series(df[B + R].values.ravel()).value_counts()
    w = w[counts.reindex(w.index).fillna(0) >= 10]
    print("\nstrongest pro picks (min 10 games):", ", ".join(w.index[-8:][::-1]))
    print("weakest pro picks:               ", ", ".join(w.index[:8]))

    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump({"model": model, "heroes": heroes, "games": len(df)}, f)
    print("\nsaved model.pkl")


if __name__ == "__main__":
    main()
