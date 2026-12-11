"""Build the GalaxyZoo2_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<dr7objid>.jpg,
at native 224x224px.

Reads gz2_selected.csv (500 picks per class, 400 train / 100 test, from
select_samples.py) and fetches each galaxy's image by RA/Dec from the
Legacy Survey (DECaLS) cutout service -- the legacy SDSS DR7 cutout
servers (skyservice.pha.jhu.edu / skyserver.sdss.org) that produced the
original GZ2 images are unreachable (timed out on every host/retry
tried, while general internet access was fine, so this looks like those
specific legacy services being offline rather than a local issue).
"""
import argparse
import concurrent.futures
import csv
import pathlib
import time

import requests

CUTOUT_URL = "https://www.legacysurvey.org/viewer/jpeg-cutout"
PIXSCALE = 0.4  # arcsec/pixel -> ~89.6 arcsec field of view at 224px
SIZE = 224
LAYER = "ls-dr9"
MIN_BYTES = 2000  # legacysurvey returns a tiny flat-grey jpeg for no-coverage tiles


def fetch_one(args):
    dr7objid, cls, split, ra, dec, out_root, session = args
    dest = out_root / split / cls / f"{dr7objid}.jpg"
    if dest.exists() and dest.stat().st_size >= MIN_BYTES:
        return dr7objid, True, None
    dest.parent.mkdir(parents=True, exist_ok=True)
    params = {"ra": ra, "dec": dec, "layer": LAYER, "pixscale": PIXSCALE, "size": SIZE}
    last_err = None
    # Legacy Survey rate-limits hard above a few parallel workers (HTTP 429),
    # so retry with exponential backoff rather than giving up quickly.
    for attempt in range(6):
        try:
            resp = session.get(CUTOUT_URL, params=params, timeout=30)
            if resp.status_code == 200 and len(resp.content) >= MIN_BYTES:
                dest.write_bytes(resp.content)
                return dr7objid, True, None
        except requests.RequestException as e:
            last_err = str(e)
            time.sleep(2 * (attempt + 1))
            continue
        last_err = f"status={resp.status_code} bytes={len(resp.content)}"
        time.sleep(5 * (attempt + 1))
    return dr7objid, False, last_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected-csv", default="gz2_selected.csv")
    ap.add_argument("--output-dir", default="../GalaxyZoo2_subset")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    with open(args.selected_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    out_root = pathlib.Path(args.output_dir)
    session = requests.Session()
    jobs = [
        (row["dr7objid"], row["gz2_class_10"], row["split"], float(row["ra"]), float(row["dec"]), out_root, session)
        for row in rows
    ]

    failed = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for dr7objid, ok, err in ex.map(fetch_one, jobs):
            done += 1
            if not ok:
                failed.append((dr7objid, err))
            if done % 250 == 0:
                print(f"{done}/{len(jobs)} done, {len(failed)} failed so far")

    print(f"finished: {len(jobs) - len(failed)}/{len(jobs)} succeeded")
    if failed:
        print(f"WARNING: {len(failed)} failed")
        for f in failed[:20]:
            print("  ", f)


if __name__ == "__main__":
    main()
