"""Download the UCI diabetes readmission dataset into data/."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://archive.ics.uci.edu/static/public/296/"
       "diabetes+130-us+hospitals+for+years+1999-2008.zip")


def main() -> None:
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    target = data / "diabetic_data.csv"
    if target.exists():
        print(f"already present: {target}")
        return
    archive = data / "diabetes.zip"
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data)
    archive.unlink()
    print(f"wrote {target} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
