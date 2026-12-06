"""Download MPL pro-match drafts from Liquipedia into data/drafts.csv.

Data: Liquipedia (https://liquipedia.net/mobilelegends), CC BY-SA 3.0.
Uses the MediaWiki API for raw wikitext, one request every 3 seconds,
with responses cached in data/cache/ so reruns don't hit the site again.

    python3 scrape.py                  # default leagues and seasons
    python3 scrape.py --seasons 16 17 18
"""
import argparse, csv, gzip, json, os, re, time, urllib.parse, urllib.request

API = "https://liquipedia.net/mobilelegends/api.php"
UA = "mlbb-draft-predictor/0.1 (student ML project)"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "cache")
DELAY = 3.0
_last = 0.0


def api(params):
    global _last
    params = dict(params, format="json")
    key = re.sub(r"[^A-Za-z0-9]+", "_", json.dumps(params, sort_keys=True))[:180]
    path = os.path.join(CACHE, key + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    wait = DELAY - (time.time() - _last)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
    _last = time.time()
    data = json.loads(raw)
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    return data


def subpages(prefix):
    d = api({"action": "query", "list": "prefixsearch", "pssearch": prefix, "pslimit": 50})
    return [p["title"] for p in d["query"]["prefixsearch"]]


def wikitext(title):
    d = api({"action": "query", "prop": "revisions", "rvprop": "content",
             "rvslots": "main", "titles": title})
    page = next(iter(d["query"]["pages"].values()))
    if "revisions" not in page:
        return ""
    return page["revisions"][0]["slots"]["main"]["*"]


def blocks(text, name):
    """Yield the inside of every {{name ...}} template, handling nesting."""
    start = "{{" + name
    i = 0
    while True:
        i = text.find(start, i)
        if i < 0:
            return
        nxt = text[i + len(start):i + len(start) + 1]
        if nxt and (nxt.isalnum() or nxt == "_"):
            i += 1
            continue
        depth, j = 0, i
        while j < len(text):
            if text.startswith("{{", j):
                depth += 1; j += 2
            elif text.startswith("}}", j):
                depth -= 1; j += 2
                if depth == 0:
                    break
            else:
                j += 1
        yield text[i + 2:j - 2]
        i = j


def field(body, key):
    m = re.search(r"\|\s*" + re.escape(key) + r"\s*=\s*([^|}\n]*)", body)
    return m.group(1).strip() if m else ""


ALIASES = {
    "khu": "khufra", "ceci": "cecilion", "luo": "luo yi", "obsi": "obsidia",
    "xb": "x.borg", "x borg": "x.borg", "dyr": "dyrroth", "bea": "beatrix",
    "yisunshin": "yi sun shin", "yss": "yi sun shin", "lapulapu": "lapu lapu",
    "nova": "novaria", "lapu": "lapu lapu", "yi": "yi sun shin", "yi sun-shin": "yi sun shin",
    "yz": "yu zhong", "pove": "phoveus", "zx": "zhuxin", "paq": "paquito", "chang'e": "chang'e", "change": "chang'e",
}


def clean_hero(h):
    h = re.sub(r"\s+", " ", h.strip().lower())
    return ALIASES.get(h, h)


def team_name(opp):
    m = re.search(r"TeamOpponent\s*\|\s*([^|}]+)", opp)
    return m.group(1).strip() if m else ""


def parse_page(title, text, league, season):
    rows = []
    for match in blocks(text, "Match"):
        opp1 = re.search(r"\|\s*opponent1\s*=\s*(\{\{.*?\}\})", match, re.S)
        opp2 = re.search(r"\|\s*opponent2\s*=\s*(\{\{.*?\}\})", match, re.S)
        t1 = team_name(opp1.group(1)) if opp1 else ""
        t2 = team_name(opp2.group(1)) if opp2 else ""
        date = re.sub(r"\{\{.*", "", field(match, "date")).strip()
        for g, mp in enumerate(blocks(match, "Map"), 1):
            winner = field(mp, "winner")
            if winner not in ("1", "2"):
                continue
            picks = {t: [clean_hero(field(mp, f"t{t}h{k}")) for k in range(1, 6)] for t in (1, 2)}
            bans = {t: [clean_hero(field(mp, f"t{t}b{k}")) for k in range(1, 6)] for t in (1, 2)}
            if not all(all(picks[t]) for t in (1, 2)):
                continue
            side1 = field(mp, "team1side").lower() or "blue"
            blue, red = (1, 2) if side1 != "red" else (2, 1)
            name = {1: t1, 2: t2}
            row = {
                "league": league, "season": season, "page": title, "date": date, "game": g,
                "blue_team": name[blue], "red_team": name[red],
                "length": field(mp, "length"),
                "blue_win": 1 if int(winner) == blue else 0,
            }
            for k in range(5):
                row[f"blue_h{k+1}"] = picks[blue][k]
                row[f"red_h{k+1}"] = picks[red][k]
                row[f"blue_b{k+1}"] = bans[blue][k]
                row[f"red_b{k+1}"] = bans[red][k]
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leagues", nargs="+", default=["Philippines", "Indonesia", "Malaysia"])
    ap.add_argument("--seasons", nargs="+", type=int, default=[16, 17, 18])
    ap.add_argument("--out", default=os.path.join(HERE, "data", "drafts.csv"))
    a = ap.parse_args()

    rows = []
    for league in a.leagues:
        for s in a.seasons:
            base = f"MPL/{league}/Season {s}"
            pages = [base] + [p for p in subpages(base + "/") if p.startswith(base + "/")]
            for title in pages:
                n = 0
                text = wikitext(title)
                got = parse_page(title, text, league, s)
                rows.extend(got)
                n += len(got)
                print(f"{title}: {n} games")

    seen, uniq = set(), []
    for r in rows:
        k = (r["blue_team"], r["red_team"], r["date"], r["game"])
        if k not in seen:
            seen.add(k); uniq.append(r)

    # Liquipedia editors use short names too (guin, rafa, gatot...). Map a short
    # name to the one longer hero name it is the start of, if there is exactly one.
    hero_cols = [c for c in (uniq[0].keys() if uniq else []) if re.match(r"(blue|red)_[hb]\d", c)]
    names = {r[c] for r in uniq for c in hero_cols if r[c]}
    key = lambda n: re.sub(r"[ .\-']", "", n)
    full = {}
    for n in names:  # same hero written with/without spaces: keep the spaced form
        twins = sorted((m for m in names if key(m) == key(n)), key=lambda m: -m.count(" "))
        if twins[0] != n:
            full[n] = twins[0]
    for n in names:
        if n in full:
            continue
        longer = {full.get(m, m) for m in names if len(key(m)) > len(key(n)) and key(m).startswith(key(n))}
        if len(longer) == 1:
            full[n] = longer.pop()
    for r in uniq:
        for c in hero_cols:
            r[c] = full.get(r[c], r[c])
    if full:
        print("merged short names:", ", ".join(f"{k}->{v}" for k, v in sorted(full.items())))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cols = list(uniq[0].keys()) if uniq else []
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(uniq)
    print(f"\nsaved {len(uniq)} games -> {a.out}")


if __name__ == "__main__":
    main()
