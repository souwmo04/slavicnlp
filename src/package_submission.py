"""Package submissions/runN_*/<LANG>.tsv into the official <team>_submission.zip.

Format (organisers' SUBMISSION_README.md): flat zip with <team>_README.txt and
<LANG>_<run>.tsv files, header `slavicnlp_id<TAB>disinformation_flag`, UTF-8, no BOM.

    python src/package_submission.py --team MyTeam --readme submissions/MyTeam_README.txt
"""
import argparse
import re
import zipfile
from pathlib import Path

import pandas as pd

LANGS = ["EN", "PL", "RU", "SK"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True)
    ap.add_argument("--readme", required=True, help="text file copied in as <team>_README.txt")
    ap.add_argument("--runs_dir", default="submissions")
    ap.add_argument("--out_dir", default="submissions")
    a = ap.parse_args()

    if not re.fullmatch(r"[\w.\-]+", a.team):
        raise SystemExit("team name: use letters, digits, '-', '_' only")
    runs = sorted(p for p in Path(a.runs_dir).glob("run[0-9]*_*") if p.is_dir())
    runs = sorted(runs, key=lambda p: int(re.match(r"run(\d+)_", p.name).group(1)))
    if not 1 <= len(runs) <= 5:
        raise SystemExit(f"expected 1-5 run folders, found {len(runs)}")

    out = Path(a.out_dir) / f"{a.team}_submission.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{a.team}_README.txt", Path(a.readme).read_text(encoding="utf-8"))
        for i, run in enumerate(runs, start=1):
            for lang in LANGS:
                df = pd.read_csv(run / f"{lang}.tsv", sep="\t", dtype={"disinformation_flag": int})
                df = df.rename(columns={"documentID": "slavicnlp_id"})[["slavicnlp_id", "disinformation_flag"]]
                zf.writestr(f"{lang}_{i}.tsv", df.to_csv(sep="\t", index=False, lineterminator="\n"))
            print(f"run {i} <- {run.name}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
