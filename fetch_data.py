"""Download the two DB II v2.1.0 files at the pinned repository commit and check their sha256.
Usage: python fetch_data.py data"""
import hashlib
import os
import sys
import urllib.request

COMMIT = "c527d6115ebadb4725a4e1406b2439a7a1ffd214"
BASE = f"https://raw.githubusercontent.com/CenterForTheBuiltEnvironment/ashrae-db-II/{COMMIT}/v2.1.0/"
FILES = {
    "db_measurements_v2.1.0.csv.gz": "9722be588ec3e779de21679513711e2d980138359a1b44bb9775e9499bc68380",
    "db_metadata.csv": "af6770a2b469f079cd172bd6632d1ae726a3a663515126816ff6d2d8f51bfc10",
}


def main(out):
    os.makedirs(out, exist_ok=True)
    for name, want in FILES.items():
        path = os.path.join(out, name)
        if not os.path.exists(path):
            print(f"downloading {name}")
            urllib.request.urlretrieve(BASE + name, path)
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if got != want:
            os.remove(path)
            sys.exit(f"sha256 mismatch for {name}, file removed. Expected {want}, got {got}")
        print(f"ok {name} {got[:12]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
