# mlbb draft predictor

predicts who wins an mlbb pro match from the draft, and suggests your best last pick. trained on 1,620 MPL games (PH, ID, MY, seasons 16 to 18, aug 2025 to late 2026) scraped from liquipedia.

**try it in your browser: https://rynlarps.github.io/mlbb-draft-predictor/** (no install, works on phone too)

> **heads up:** this model only knows the late 2026 pro meta (MPL PH/ID/MY seasons 16 to 18). after new patches, hero reworks or new heroes it gets stale until it's retrained on newer games. heroes nobody picked in those seasons (aamon, aldous, alucard, chang'e, diggie, floryn, johnson, julian, karina, layla, natalia, popol and kupa, silvanna, vale, yin, zilong) are in the pool but count as neutral, since there's no pro data on them.

## run it

```
python3 -m venv .venv
.venv/bin/pip install scikit-learn pandas numpy

python3 scrape.py              # downloads drafts -> data/drafts.csv (cached, ~3 min first time)
.venv/bin/python train.py      # trains + evaluates -> model.pkl
```

predict a full draft:

```
.venv/bin/python predict.py --blue barats nolan novaria melissa mathilda \
                            --red  alice hirara rafaela claude belerick
```

give one side only 4 heroes and it ranks the best 5th pick:

```
.venv/bin/python predict.py --blue barats nolan novaria melissa \
                            --red  alice hirara rafaela claude belerick --banned freya atlas
```

add the teams so team strength counts (leave them out for two average teams):

```
.venv/bin/python predict.py --blue-team "team liquid ph" --red-team "aurora gaming ph" \
                            --blue barats nolan novaria melissa mathilda \
                            --red  alice hirara rafaela claude belerick
```

compare v1 and v2 on held-out games:

```
.venv/bin/python experiment.py
```

## how it works

- each game becomes a row: one column per hero, +1 if blue picked it, -1 if red did, plus a blue-side column
- **v2 adds team strength**: an elo rating per team, updated after every game. each game only sees ratings from before it was played, so no peeking at results. ratings shrink 25% toward average at each new season (rosters change)
- every game is also added flipped (red becomes blue) so the model learns hero strength, not side
- logistic regression, regularization picked by 5-fold cross validation (a game and its flip always stay in the same fold so nothing leaks)
- tested on games it never saw: the season 18 playoffs of all three leagues (113 games)

## results (v2)

`experiment.py` trains every version the same way and scores them on the same games. settings were picked on the S17 playoffs first, then the S18 playoffs were checked once.

| model | S17 playoffs (used to choose) | S18 playoffs (final test) |
|---|---|---|
| always guess blue | 49.0% | 53.1% |
| v1: heroes only | 45.9% | 52.2% |
| team elo only | **66.3%** | **58.4%** |
| heroes + hero pairs (synergy, counters) | 42.9% | 47.8% |
| heroes + elo (the web version) | 61.2% | **58.4%** |
| heroes + elo + hero pairs | 58.2% | 54.0% |

honest take:

- **who's playing matters way more than what they pick.** team elo adds about 5 to 6 points
- **hero pair features made it worse.** with ~1,600 games most pairs are seen only a handful of times, so their win rates are mostly noise, and the meta shifts between seasons
- 113 test games is small. the 95% range for 58.4% is roughly 49% to 67%, and the gain over v1 is somewhere between -2 and +14 points. likely real, not proven
- (v1 scored 54.0% in the old script and 52.2% here. same model, the only change is game order in cross validation, which flips 2 test games. that's how noisy 113 games is)

next things to try: more data (older seasons, MSC, M-series, MDL), patch features, player-level ratings.

## data

match data from [Liquipedia](https://liquipedia.net/mobilelegends), licensed CC BY-SA 3.0. the scraper uses the mediawiki api with one request every 3 seconds and caches everything.

## web version

`web/index.html` is a draft screen: pick the two teams at the top of each side (team strength is part of the odds), follow the MPL ban/pick order, see the live win %, and get pick and ban suggestions. it also has a role filter (roles come from which pick slot a hero is played in on liquipedia: exp, jungle, mid, gold, roam), counter picks and duo synergy from head-to-head pro records, and only suggests heroes for roles your side hasn't filled. play it online at the link up top, or just open the file locally in a browser. after retraining, run `.venv/bin/python export_web.py` to refresh `web/model.js`. the `web/` folder works as-is on GitHub Pages or Netlify.

hero icons come from liquipedia via `python3 fetch_icons.py` (obsidia from the mlbb fandom wiki) (art © moonton, used for a non-commercial fan tool).
