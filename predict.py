"""Predict who wins a draft, or suggest the best last pick.

    .venv/bin/python predict.py --blue barats nolan novaria melissa mathilda \
                                --red  alice hirara rafaela claude belerick
    # leave blue with 4 heroes to get the top suggestions for the 5th pick:
    .venv/bin/python predict.py --blue barats nolan novaria melissa \
                                --red  alice hirara rafaela claude belerick
"""
import argparse, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def norm(h):
    return h.strip().lower().replace("-", " ").replace("_", " ")


def vec(blue, red, heroes):
    idx = {h: i for i, h in enumerate(heroes)}
    x = np.zeros(len(heroes) + 1)
    x[-1] = 1.0
    for h in blue: x[idx[h]] += 1
    for h in red: x[idx[h]] -= 1
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blue", nargs="+", required=True)
    ap.add_argument("--red", nargs="+", required=True)
    ap.add_argument("--banned", nargs="*", default=[])
    a = ap.parse_args()

    with open(os.path.join(HERE, "model.pkl"), "rb") as f:
        m = pickle.load(f)
    model, heroes = m["model"], m["heroes"]
    known = set(heroes)
    blue, red, banned = [norm(h) for h in a.blue], [norm(h) for h in a.red], {norm(h) for h in a.banned}
    unknown = [h for h in blue + red if h not in known]
    if unknown:
        sys.exit(f"not in training data (check spelling): {', '.join(unknown)}")

    if len(blue) == 5 and len(red) == 5:
        p = model.predict_proba([vec(blue, red, heroes)])[0, 1]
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
        p = model.predict_proba([vec(b, r, heroes)])[0, 1]
        out.append((p if side == "blue" else 1 - p, h))
    out.sort(reverse=True)
    print(f"best picks for {side}:")
    for p, h in out[:8]:
        print(f"  {h:<14} {p:.0%} win chance")


if __name__ == "__main__":
    main()
