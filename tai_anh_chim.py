"""Download bird photos from iNaturalist for the classifier.

    pip install requests
    python tai_anh_chim.py --moi-lop 5      # quick try, 5 photos per class
    python tai_anh_chim.py --moi-lop 150    # the real download

Output:
    dataset_v2/<class>/<observation_id>.jpg
    dataset_v2/metadata.csv   (species, photographer, licence, link to the original)

Only "research grade" observations, whose species the iNaturalist community has
confirmed, and only Creative Commons photos. One photo per observation and at
most 3 per photographer in each class, so near-identical photos stay rare.
It takes the newest observations first, so a later run gives different photos.
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import requests

API = "https://api.inaturalist.org/v1"
HEADERS = {"User-Agent": "wsms-bird-classifier (student project)"}
LICENSES = {"cc0", "cc-by", "cc-by-nc"}
FIELDS = ["file", "label", "species", "observation_id", "photo_id",
          "observer", "license", "attribution", "source"]

# Class name -> scientific name. Same ten classes as the old model,
# with species or genera that live in Vietnam.
CLASSES = {
    "bo_nong": "Pelecanus philippensis",   # spot-billed pelican
    "boi_ca": "Alcedo",                    # small blue kingfishers (genus)
    "chao_mao": "Pycnonotus jocosus",      # red-whiskered bulbul
    "chim_en": "Hirundo rustica",          # barn swallow
    "chim_go_kien": "Dinopium javanense",  # common flameback woodpecker
    "chim_sao": "Acridotheres tristis",    # common myna
    "chim_se": "Passer montanus",          # Eurasian tree sparrow
    "dieu_hau": "Milvus migrans",          # black kite
    "mong_bien": "Chroicocephalus",        # brown-headed, black-headed and related gulls (genus)
    "qua": "Corvus macrorhynchos",         # large-billed crow
}


def get(url, params=None, tries=4):
    """GET with retries when the network fails or the server is busy."""
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                return r
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(5 * (i + 1))
    raise RuntimeError(f"Download failed after {tries} tries: {url}")


def find_taxon(name):
    """Return the iNaturalist id of the bird with exactly this scientific name."""
    results = get(f"{API}/taxa", {"q": name, "is_active": "true"}).json()["results"]
    for t in results:
        if t["name"].lower() == name.lower() and t.get("iconic_taxon_name") == "Aves":
            return t["id"]
    raise ValueError(f"No bird named '{name}'")


def pick_photo(obs):
    """First photo with a licence we can use, or None."""
    for p in obs.get("photos", []):
        if (p.get("license_code") or "").lower() in LICENSES and p.get("url"):
            return p
    return None


def collect(label, name, want, per_user, root, writer, done):
    taxon = find_taxon(name)
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    have = [r for r in done if r["label"] == label]
    seen = {r["observation_id"] for r in have}
    users = Counter(r["observer"] for r in have)
    n, last_id = len(have), None

    while n < want:
        params = {"taxon_id": taxon, "quality_grade": "research", "photos": "true",
                  "photo_license": ",".join(sorted(LICENSES)),
                  "order_by": "id", "order": "desc", "per_page": 200}
        if last_id:
            params["id_below"] = last_id
        results = get(f"{API}/observations", params).json()["results"]
        time.sleep(1)
        if not results:
            break
        last_id = results[-1]["id"]
        for obs in results:
            if n >= want:
                break
            oid, user = str(obs["id"]), obs["user"]["login"]
            photo = pick_photo(obs)
            if photo is None or oid in seen or users[user] >= per_user:
                continue
            try:
                img = get(photo["url"].replace("square", "large")).content
            except (RuntimeError, requests.HTTPError):
                continue
            path = folder / f"{oid}.jpg"
            path.write_bytes(img)
            writer.writerow({
                "file": path.relative_to(root).as_posix(), "label": label,
                "species": (obs.get("taxon") or {}).get("name", ""),
                "observation_id": oid, "photo_id": photo["id"], "observer": user,
                "license": photo["license_code"],
                "attribution": photo.get("attribution", ""),
                "source": f"https://www.inaturalist.org/observations/{oid}"})
            seen.add(oid)
            users[user] += 1
            n += 1
            time.sleep(0.5)
    return n, len(users)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moi-lop", type=int, default=150, help="photos per class")
    ap.add_argument("--moi-nguoi", type=int, default=3, help="most photos per photographer")
    ap.add_argument("--thu-muc", default="dataset_v2", help="output folder")
    a = ap.parse_args()

    root = Path(a.thu_muc)
    root.mkdir(exist_ok=True)
    meta = root / "metadata.csv"
    done = []
    if meta.exists():                      # a second run continues, without duplicates
        with meta.open(encoding="utf-8", newline="") as f:
            done = list(csv.DictReader(f))
    with meta.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if not done:
            w.writeheader()
        for label, name in CLASSES.items():
            try:
                n, u = collect(label, name, a.moi_lop, a.moi_nguoi, root, w, done)
            except ValueError as e:        # wrong name: report it and go on
                print(f"{label:14s} SKIPPED: {e}")
                continue
            f.flush()
            note = "" if n >= a.moi_lop else "  <-- not enough photos"
            print(f"{label:14s} {name:22s} {n:4d} photos, {u} photographers{note}")


if __name__ == "__main__":
    main()
