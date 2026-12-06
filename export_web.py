"""Write web/model.js from model.pkl + data/drafts.csv for the draft web page.

    .venv/bin/python export_web.py
"""
import json, os, pickle
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B = [f"blue_h{i}" for i in range(1, 6)]
R = [f"red_h{i}" for i in range(1, 6)]
BB = [f"blue_b{i}" for i in range(1, 6)]
RB = [f"red_b{i}" for i in range(1, 6)]


def main():
    with open(os.path.join(HERE, "model.pkl"), "rb") as f:
        m = pickle.load(f)
    model, heroes = m["model"], m["heroes"]
    df = pd.read_csv(os.path.join(HERE, "data", "drafts.csv"))
    n = len(df)

    stats = {h: {"p": 0, "w": 0, "b": 0} for h in heroes}
    for row in df.itertuples(index=False):
        d = row._asdict()
        for c in B:
            stats[d[c]]["p"] += 1; stats[d[c]]["w"] += d["blue_win"]
        for c in R:
            stats[d[c]]["p"] += 1; stats[d[c]]["w"] += 1 - d["blue_win"]
        for c in BB + RB:
            h = d[c]
            if isinstance(h, str) and h in stats:
                stats[h]["b"] += 1

    coef = model.coef_[0]
    out = {
        "games": n,
        "seasons": sorted({f"{l} S{s}" for l, s in zip(df.league, df.season)}),
        "bias": float(model.intercept_[0]),
        "side": float(coef[-1]),
        "heroes": [
            {"n": h, "k": round(float(coef[i]), 4), **stats[h]}
            for i, h in enumerate(heroes)
        ],
    }
    os.makedirs(os.path.join(HERE, "web"), exist_ok=True)
    with open(os.path.join(HERE, "web", "model.js"), "w") as f:
        f.write("window.MODEL = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"wrote web/model.js ({len(heroes)} heroes, {n} games)")


if __name__ == "__main__":
    main()
