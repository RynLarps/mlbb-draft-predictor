"""Write web/model.js from model.pkl + data/drafts.csv for the draft web page.

Besides the model weights it exports, per hero:
  - pro picks, wins and bans
  - roles: Liquipedia lists each team's picks as exp, jungle, mid, gold, roam,
    so a hero's role is whichever pick slot it shows up in
  - head-to-head ("vs") and same-team ("with") records against every other hero
and each current team's Elo rating, for the team picker.

    .venv/bin/python export_web.py
"""
import json, os, pickle
from collections import Counter, defaultdict
from itertools import combinations
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B = [f"blue_h{i}" for i in range(1, 6)]
R = [f"red_h{i}" for i in range(1, 6)]
BB = [f"blue_b{i}" for i in range(1, 6)]
RB = [f"red_b{i}" for i in range(1, 6)]
ROLES = ["exp", "jungle", "mid", "gold", "roam"]
MIN_PAIR = 3  # pairs seen fewer times than this are left out
# heroes with no MPL picks in the data: shown in the pool with a neutral rating
# and their usual role (no pick slots to infer it from)
UNPICKED = {
    "aamon": "jungle", "aldous": "exp", "alucard": "jungle", "chang'e": "mid",
    "diggie": "roam", "floryn": "roam", "johnson": "roam", "julian": "jungle",
    "karina": "jungle", "layla": "gold", "natalia": "roam", "popol and kupa": "gold",
    "silvanna": "exp", "vale": "mid", "yin": "exp", "zilong": "exp",
}


def main():
    with open(os.path.join(HERE, "model.pkl"), "rb") as f:
        m = pickle.load(f)
    model, heroes = m["model"], m["heroes"]
    df = pd.read_csv(os.path.join(HERE, "data", "drafts.csv"))
    n = len(df)

    stats = {h: {"p": 0, "w": 0, "b": 0} for h in heroes}
    slots = defaultdict(Counter)
    vs = defaultdict(lambda: [0, 0])    # (a, b): games a faced b, wins for a
    wth = defaultdict(lambda: [0, 0])   # (a, b) a<b: games together, wins
    for row in df.itertuples(index=False):
        d = row._asdict()
        teams = [([d[c] for c in B], d["blue_win"]), ([d[c] for c in R], 1 - d["blue_win"])]
        for picks, won in teams:
            for i, h in enumerate(picks):
                stats[h]["p"] += 1; stats[h]["w"] += won
                slots[h][i] += 1
            for a, b in combinations(sorted(picks), 2):
                wth[(a, b)][0] += 1; wth[(a, b)][1] += won
        (bp, bw), (rp, rw) = teams
        for a in bp:
            for b in rp:
                vs[(a, b)][0] += 1; vs[(a, b)][1] += bw
                vs[(b, a)][0] += 1; vs[(b, a)][1] += rw
        for c in BB + RB:
            h = d[c]
            if isinstance(h, str) and h in stats:
                stats[h]["b"] += 1

    def roles(h):
        t = sum(slots[h].values())
        if not t:
            return []
        main_slot = slots[h].most_common(1)[0][0]
        extra = [i for i, c in slots[h].items() if i != main_slot and c / t >= 0.2]
        return [ROLES[i] for i in [main_slot] + sorted(extra)]

    idx = {h: i for i, h in enumerate(heroes)}
    coef = model.coef_[0]
    out = {
        "games": n,
        "seasons": sorted({f"{l} S{s}" for l, s in zip(df.league, df.season)}),
        "bias": float(model.intercept_[0]),
        "side": float(coef[-1]),
        "elo": float(coef[-2]),  # weight on (blue Elo - red Elo) / 400
        # teams from the latest season: [name, league, Elo]
        "teams": [[t, lg, r] for t, (lg, r) in sorted(m["teams"].items())],
        "heroes": [
            {"n": h, "k": round(float(coef[i]), 4), "r": roles(h), **stats[h]}
            for i, h in enumerate(heroes)
        ] + [
            {"n": h, "k": 0, "r": [r], "p": 0, "w": 0, "b": 0}
            for h, r in UNPICKED.items() if h not in idx
        ],
        # [hero index a, hero index b, games, wins for a]
        "vs": [[idx[a], idx[b], g, w] for (a, b), (g, w) in vs.items() if g >= MIN_PAIR],
        "with": [[idx[a], idx[b], g, w] for (a, b), (g, w) in wth.items() if g >= MIN_PAIR],
    }
    os.makedirs(os.path.join(HERE, "web"), exist_ok=True)
    with open(os.path.join(HERE, "web", "model.js"), "w") as f:
        f.write("window.MODEL = " + json.dumps(out, separators=(",", ":")) + ";\n")
    size = os.path.getsize(os.path.join(HERE, "web", "model.js")) // 1024
    print(f"wrote web/model.js ({len(heroes)} heroes, {n} games, "
          f"{len(out['vs'])} matchups, {len(out['with'])} duos, {size} KB)")


if __name__ == "__main__":
    main()
