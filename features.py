"""Shared feature code for v2: team names, game order, Elo, hero pair scores."""
import re
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd

B = [f"blue_h{i}" for i in range(1, 6)]
R = [f"red_h{i}" for i in range(1, 6)]

# same team written different ways on Liquipedia (after lowercasing)
ALIASES = {
    "evos esports": "evos", "geek fam indonesia": "geek fam id", "navi": "natus vincere",
    "onic ph": "onic philippines", "aurora ph": "aurora gaming ph", "ig": "invictus gaming",
    "srg.og": "selangor red giants",
}

ELO_START = 1500
MIN_PAIR = 3     # hero pairs seen fewer times than this count as neutral
PRIOR = 10       # pair win rates are pulled toward 50% as if from 10 extra games


def team(name):
    n = re.sub(r"\s+", " ", str(name).strip().lower())
    return ALIASES.get(n, n)


def load(path):
    """Read drafts.csv, clean team names and sort games in the order they were played."""
    df = pd.read_csv(path)
    df["blue_team"] = df.blue_team.map(team)
    df["red_team"] = df.red_team.map(team)
    clean = df.date.str.replace(r"\s*,\s*", ", ", regex=True).str.replace(" - ", " ")
    df["when"] = pd.to_datetime(clean, format="mixed")
    df["row"] = np.arange(len(df))
    return df.sort_values(["when", "row"]).reset_index(drop=True)


def elo(df, k=24, carry=0.75):
    """Each team's Elo rating going into every game (only earlier results are used).

    k:     how much one result moves a rating
    carry: at a new season ratings shrink toward 1500 (rosters change)
    Returns pre-game (blue, red) ratings and the final ratings after all games.
    """
    r = defaultdict(lambda: ELO_START)
    season = {}
    pre_b, pre_r = np.zeros(len(df)), np.zeros(len(df))
    for i, g in enumerate(df.itertuples(index=False)):
        for t in (g.blue_team, g.red_team):
            if t in season and season[t] != g.season:
                r[t] = ELO_START + carry * (r[t] - ELO_START)
            season[t] = g.season
        rb, rr = r[g.blue_team], r[g.red_team]
        pre_b[i], pre_r[i] = rb, rr
        exp_b = 1 / (1 + 10 ** ((rr - rb) / 400))
        r[g.blue_team] += k * (g.blue_win - exp_b)
        r[g.red_team] -= k * (g.blue_win - exp_b)
    return pre_b, pre_r, dict(r)


def pair_tables(df):
    """Win records for heroes on the same team ("with") and facing each other ("vs")."""
    wth = defaultdict(lambda: [0, 0])  # (a, b) a<b: games together, wins
    vs = defaultdict(lambda: [0, 0])   # (a, b): games a faced b, wins for a
    for g in df[B + R + ["blue_win"]].itertuples(index=False):
        bp, rp, bw = list(g[:5]), list(g[5:10]), g[10]
        for picks, won in ((bp, bw), (rp, 1 - bw)):
            for a, b in combinations(sorted(picks), 2):
                wth[(a, b)][0] += 1; wth[(a, b)][1] += won
        for a in bp:
            for b in rp:
                vs[(a, b)][0] += 1; vs[(a, b)][1] += bw
                vs[(b, a)][0] += 1; vs[(b, a)][1] += 1 - bw
    return dict(wth), dict(vs)


def edge(rec):
    """Smoothed win rate minus 50% for one pair record (0 if too few games)."""
    if rec is None or rec[0] < MIN_PAIR:
        return 0.0
    g, w = rec
    return (w + PRIOR * 0.5) / (g + PRIOR) - 0.5


def pair_scores(blue, red, wth, vs):
    """synergy: blue duos minus red duos. counter: blue heroes vs red heroes."""
    syn = sum(edge(wth.get(tuple(sorted(p)))) for p in combinations(blue, 2)) \
        - sum(edge(wth.get(tuple(sorted(p)))) for p in combinations(red, 2))
    ctr = sum(edge(vs.get((a, b))) for a in blue for b in red)
    return syn, ctr
