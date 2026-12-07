"""v1 vs v2 comparison on the same held-out games (season 18 playoffs).

Everything that gets tuned (Elo settings, regularization) is picked using
training games only. The test games are looked at once, at the end.

    .venv/bin/python experiment.py
"""
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from features import B, R, load, elo, pair_tables, pair_scores

HERE = os.path.dirname(os.path.abspath(__file__))
CS = [0.03, 0.1, 0.3, 1.0]


def hero_matrix(df, heroes):
    idx = {h: i for i, h in enumerate(heroes)}
    X = np.zeros((len(df), len(heroes)))
    for r, g in enumerate(df[B + R].itertuples(index=False)):
        for h in g[:5]: X[r, idx[h]] += 1
        for h in g[5:]: X[r, idx[h]] -= 1
    return X


def pairs_for(rows, ref):
    wth, vs = pair_tables(ref)
    return np.array([pair_scores(list(g[:5]), list(g[5:]), wth, vs)
                     for g in rows[B + R].itertuples(index=False)])


def oof_pairs(train, folds=5):
    """Pair scores for training games, each computed WITHOUT that game's own result."""
    out = np.zeros((len(train), 2))
    for a, b in KFold(folds, shuffle=True, random_state=0).split(train):
        out[b] = pairs_for(train.iloc[b], train.iloc[a])
    return out


def mirrored(X, y):
    # every feature flips sign when you swap sides; last column is "blue side"
    Xm = -X.copy()
    Xm[:, -1] = -1.0
    return np.vstack([X, Xm]), np.concatenate([y, 1 - y])


def fit(Xtr, ytr):
    n = len(Xtr) // 2
    groups = np.concatenate([np.arange(n)] * 2)
    scores = {C: cross_val_score(LogisticRegression(C=C, max_iter=5000), Xtr, ytr,
                                 cv=GroupKFold(5), groups=groups).mean() for C in CS}
    C = max(scores, key=scores.get)
    return LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr), C, scores[C]


VARIANTS = [("always blue", None), ("v1: heroes", ["hero"]), ("team Elo only", ["elo"]),
            ("heroes + combos/counters", ["hero", "pair"]), ("heroes + Elo", ["hero", "elo"]),
            ("heroes + Elo + combos", ["hero", "elo", "pair"])]


def run(df, train_mask, test_mask, elo_diff, heroes, label):
    """Train every variant on train_mask games and score it on test_mask games."""
    train, test = df[train_mask], df[test_mask]
    y_tr, y_te = train.blue_win.values, test.blue_win.values
    H = hero_matrix(df, heroes)
    E = elo_diff[:, None]
    tr = {"hero": H[train_mask], "elo": E[train_mask], "pair": oof_pairs(train)}
    te = {"hero": H[test_mask], "elo": E[test_mask], "pair": pairs_for(test, train)}
    print(f"\n{label}: train {len(train)} games, test {len(test)} games")
    print(f"{'model':28} {'cv acc':>7} {'test acc':>9} {'log loss':>9}")
    preds = {}
    for name, cols in VARIANTS:
        if cols is None:
            p = np.full(len(test), y_tr.mean())
            cv = max(y_tr.mean(), 1 - y_tr.mean())
        else:
            Xtr = np.hstack([tr[c] for c in cols] + [np.ones((len(train), 1))])
            Xte = np.hstack([te[c] for c in cols] + [np.ones((len(test), 1))])
            m, C, cv = fit(*mirrored(Xtr, y_tr))
            p = m.predict_proba(Xte)[:, 1]
        preds[name] = (p > .5) == y_te
        print(f"{name:28} {cv:7.1%} {preds[name].mean():9.1%} {log_loss(y_te, p, labels=[0, 1]):9.3f}")
    return preds


def main():
    df = load(os.path.join(HERE, "data", "drafts.csv"))
    playoffs = df.page.str.contains("Playoff").values
    test_mask = (df.season == 18).values & playoffs
    val_mask = (df.season == 17).values & playoffs
    heroes = sorted(set(df[B + R].values.ravel()))

    # 1. pick Elo settings by how well Elo alone predicts games before the S17 playoffs
    early = df.when.values < df[val_mask].when.min().to_datetime64()
    best = None
    for k in [8, 16, 24, 32, 48]:
        for carry in [0.5, 0.75, 1.0]:
            pb, pr, _ = elo(df, k, carry)
            p = 1 / (1 + 10 ** ((pr - pb) / 400))
            ll = log_loss(df.blue_win.values[early], p[early])
            if best is None or ll < best[0]:
                best = (ll, k, carry)
    _, K, CARRY = best
    print(f"Elo settings picked on early games: k={K}, carry={CARRY}")
    pb, pr, _ = elo(df, K, CARRY)
    elo_diff = (pb - pr) / 400  # only earlier results feed each game's rating

    # 2. dress rehearsal: choose the model on S17 playoffs (train = everything before them)
    before_val = df.when.values < df[val_mask].when.min().to_datetime64()
    run(df, before_val, val_mask, elo_diff, heroes, "VALIDATION (S17 playoffs, used to choose)")

    # 3. the real test, looked at once: S18 playoffs (train = everything else)
    preds = run(df, ~test_mask, test_mask, elo_diff, heroes, "TEST (S18 playoffs)")

    # 4. how sure are we? resample the 113 test games 2000 times
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(test_mask.nonzero()[0]), test_mask.sum()) for _ in range(2000)]
    v1 = preds["v1: heroes"].astype(float)
    for name in ["team Elo only", "heroes + Elo"]:
        a = preds[name].astype(float)
        acc = [a[i].mean() for i in idx]
        diff = [(a[i] - v1[i]).mean() for i in idx]
        print(f"\n{name}: test accuracy 95% range {np.percentile(acc, 2.5):.1%} to {np.percentile(acc, 97.5):.1%}, "
              f"gain over v1 {np.percentile(diff, 2.5):+.1%} to {np.percentile(diff, 97.5):+.1%}")

if __name__ == "__main__":
    main()
