"""Predict who wins a draft, or suggest the best last pick.

    .venv/bin/python predict.py --blue barats nolan novaria melissa mathilda \
                                --red  alice hirara rafaela claude belerick
    # leave blue with 4 heroes to get the top suggestions for the 5th pick:
    .venv/bin/python predict.py --blue barats nolan novaria melissa \
                                --red  alice hirara rafaela claude belerick
    # add the teams so team strength (Elo) counts too:
    .venv/bin/python predict.py --blue-team "team liquid ph" --red-team "aurora gaming ph" \
                                --blue barats nolan novaria melissa mathilda \
                                --red  alice hirara rafaela claude belerick
"""
import argparse, os, pickle, sys
import numpy as np
from features import team

HERE = os.path.dirname(os.path.abspath(__file__))


def norm(h):
    return h.strip().lower().replace("-", " ").replace("_", " ")


def vec(blue, red, heroes, elo_diff=0.0):
    idx = {h: i for i, h in enumerate(heroes)}
    x = np.zeros(len(heroes) + 2)
    x[-2] = elo_diff
    x[-1] = 1.0
    for h in blue: x[idx[h]] += 1
    for h in red: x[idx[h]] -= 1
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", nargs="+", required=True)
    ap.add_argument("--red", nargs="+", required=True)
    ap.add_argument("--banned", nargs="*", default=[])
    ap.add_argument("--blue-team", help="leave out for an average team")
    ap.add_argument("--red-team", help="leave out for an average team")
    a = ap.parse_args()

    with open(os.path.join(HERE, "model.pkl"), "rb") as f:
        m = pickle.load(f)
    model, heroes = m["model"], m["heroes"]
    known = set(heroes)
    blue, red, banned = [norm(h) for h in a.blue], [norm(h) for h in a.red], {norm(h) for h in a.banned}
    unknown = [h for h in blue + red if h not in known]
    if unknown:
        sys.exit(f"not in training data (check spelling): {', '.join(unknown)}")
    rating = {}
    for side, name in (("blue", a.blue_team), ("red", a.red_team)):
        if name is None:
            rating[side] = 1500
        elif team(name) in m["teams"]:
            rating[side] = m["teams"][team(name)][1]
        else:
            sys.exit(f"unknown team {name!r}. teams: {', '.join(sorted(m['teams']))}")
    ed = (rating["blue"] - rating["red"]) / 400

    if len(blue) == 5 and len(red) == 5:
        p = model.predict_proba([vec(blue, red, heroes, ed)])[0, 1]
        print(f"blue wins: {p:.0%}   red wins: {1-p:.0%}")
        return

    side, other = ("blue", "red") if len(blue) < 5 else ("red", "blue")
    taken = set(blue) | set(red) | banned
    out = []
    for h in heroes:
        if h in taken:
            continue
        b, r = (blue + [h], red) if side == "blue" else (blue, red + [h])
        if len(b) > 5 or len(r) > 5:
            continue
        p = model.predict_proba([vec(b, r, heroes, ed)])[0, 1]
        out.append((p if side == "blue" else 1 - p, h))
    out.sort(reverse=True)
    print(f"best picks for {side}:")
    for p, h in out[:8]:
        print(f"  {h:<14} {p:.0%} win chance")


if __name__ == "__main__":
    main()
