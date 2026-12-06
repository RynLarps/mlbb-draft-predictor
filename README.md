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

## how it works

- each game becomes a row: one column per hero, +1 if blue picked it, -1 if red did, plus a blue-side column
- every game is also added flipped (red becomes blue) so the model learns hero strength, not side
- logistic regression, regularization picked by 5-fold cross validation (a game and its flip always stay in the same fold so nothing leaks)
- tested on games it never saw: the season 18 playoffs of all three leagues

## results (v1)

| | accuracy |
|---|---|
| always guess blue side | 53.1% |
| this model, S18 playoffs | 54.0% |

honest take: hero picks alone barely beat a coin flip in pro play. pro teams draft well-balanced comps, so who's playing matters more than what they pick. next things to try:

- **team strength**: add each team's recent win rate or an elo rating
- **hero pairs**: synergy and counter features (hero A + hero B together, hero A vs hero B)
- **patch features**: ranked win rates per patch from mlbbhub
- **more data**: older seasons, MSC, M-series, MDL

## data

match data from [Liquipedia](https://liquipedia.net/mobilelegends), licensed CC BY-SA 3.0. the scraper uses the mediawiki api with one request every 3 seconds and caches everything.

## web version

`web/index.html` is a draft screen: follow the MPL ban/pick order, see the live win %, and get pick and ban suggestions. it also has a role filter (roles come from which pick slot a hero is played in on liquipedia: exp, jungle, mid, gold, roam), counter picks and duo synergy from head-to-head pro records, and only suggests heroes for roles your side hasn't filled. play it online at the link up top, or just open the file locally in a browser. after retraining, run `.venv/bin/python export_web.py` to refresh `web/model.js`. the `web/` folder works as-is on GitHub Pages or Netlify.

hero icons come from liquipedia via `python3 fetch_icons.py` (obsidia from the mlbb fandom wiki) (art © moonton, used for a non-commercial fan tool).
