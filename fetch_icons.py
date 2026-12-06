"""Download hero icons from Liquipedia into web/heroes/<hero>.png.

Hero art belongs to Moonton; icons are used here for a non-commercial fan tool.
Reuses scrape.py's polite, cached API helper.

    python3 fetch_icons.py
"""
import json, os, re, time, urllib.request
from scrape import api, UA, HERE

OUT = os.path.join(HERE, "web", "heroes")


def key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def main():
    with open(os.path.join(HERE, "web", "model.js")) as f:
        heroes = [h["n"] for h in json.loads(f.read().split("=", 1)[1].rstrip(";\n"))["heroes"]]

    # every hero page carries a navbox with the current icon of every hero
    files, cont = [], {}
    while True:
        d = api({"action": "query", "prop": "images", "titles": "Alice", "imlimit": 500, **cont})
        page = next(iter(d["query"]["pages"].values()))
        files += [i["title"] for i in page.get("images", []) if i["title"].startswith("File:ML icon ")]
        if "continue" not in d:
            break
        cont = {k: v for k, v in d["continue"].items()}

    # "File:ML icon Angela 2024 v2.png" -> "angela"; keep the newest version per hero
    best = {}
    for f in files:
        name = re.sub(r"^File:ML icon |\.(png|jpg)$", "", f)
        name = re.sub(r"\s+(\d{4})(\s+v\d+)?$", "", name)
        year = re.search(r"(\d{4})(?:\s+v(\d+))?\.(?:png|jpg)$", f)
        rank = (int(year.group(1)) if year else 0, int(year.group(2) or 0) if year else 0)
        k = key(name)
        if k not in best or rank > best[k][0]:
            best[k] = (rank, f)

    def find(h):
        if key(h) in best:
            return best[key(h)][1]
        ends = [v[1] for k, v in best.items() if k.endswith(key(h))]  # zetian -> wu zetian
        return ends[0] if len(ends) == 1 else None

    want = {h: find(h) for h in heroes}
    missing = [h for h, f in want.items() if not f]
    titles = [f for f in want.values() if f]

    urls = {}
    for i in range(0, len(titles), 50):
        d = api({"action": "query", "prop": "imageinfo", "iiprop": "url",
                 "iiurlwidth": 120, "titles": "|".join(titles[i:i + 50])})
        for p in d["query"]["pages"].values():
            ii = p.get("imageinfo")
            if ii:
                urls[p["title"]] = ii[0].get("thumburl") or ii[0]["url"]

    os.makedirs(OUT, exist_ok=True)
    got = 0
    for h, f in want.items():
        if not f or f not in urls:
            continue
        path = os.path.join(OUT, key(h) + ".png")
        if not os.path.exists(path):
            req = urllib.request.Request(urls[f], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r, open(path, "wb") as out:
                out.write(r.read())
            time.sleep(1)
        got += 1
    print(f"{got}/{len(heroes)} icons in web/heroes/")
    if missing:
        print("no icon found for:", ", ".join(missing))


if __name__ == "__main__":
    main()
