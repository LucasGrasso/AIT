import os
import csv


def save_csv(rows, path, logger):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # every column any row has, in the order they first appear; empty where missing
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    logger.info(f"saved {path} ({len(rows)} rows)")
