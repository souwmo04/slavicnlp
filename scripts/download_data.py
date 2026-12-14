"""Clone the official shared-task datasets at pinned commits into data/raw/.

Usage: python scripts/download_data.py [--out data/raw]
"""
import argparse
import subprocess
from pathlib import Path

REPOS = {
    "MIPD": ("https://github.com/ArkadiusDS/MIPD.git", "51aac23c756a3837f40cf516a8b46dea92f2952a"),
    "PCoT": ("https://github.com/ArkadiusDS/PCoT.git", "b7893141e01872a896ce915429cb26b8754cd904"),
    "MALINT": ("https://github.com/ArkadiusDS/MALINT.git", "3c80e46085e945645d3c276e9914fc7938bf3cb3"),
}


def run(*cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in REPOS.items():
        dest = out / name
        if not dest.exists():
            run("git", "clone", url, str(dest))
        run("git", "-C", str(dest), "fetch", "--quiet", "origin", commit)
        run("git", "-C", str(dest), "checkout", "--quiet", commit)


if __name__ == "__main__":
    main()
