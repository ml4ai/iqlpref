#!/usr/bin/env python
"""wandb_offline_scan.py -- print the metrics an OFFLINE wandb run logged, without syncing it
(handoff §14.199: the robomimic smoke run).

An offline run keeps its history and summary in the binary transaction log
<run dir>/run-<id>.wandb; files/wandb-summary.json appears only on sync.  This reads that log
with wandb's own record reader (read-only; nothing is uploaded) and prints every history row
holding one of the requested keys, then the final summary values.

    python results/wandb_offline_scan.py <offline-run dir or its .wandb file> [--keys mean_score ...]
"""

import argparse
import glob
import json
import os
import sys


def records(path):
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore
    ds = datastore.DataStore()
    ds.open_for_scan(path)
    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = pb.Record()
        rec.ParseFromString(data)
        yield rec


def _items(items):
    out = {}
    for it in items:
        key = it.key or "/".join(it.nested_key)
        try:
            out[key] = json.loads(it.value_json)
        except Exception:                                   # noqa: BLE001
            out[key] = it.value_json
    return out


def scan(path, keys):
    rows, summary = [], {}
    for rec in records(path):
        kind = rec.WhichOneof("record_type")
        if kind == "history":
            h = _items(rec.history.item)
            if any(k in h for k in keys):
                rows.append({k: h.get(k) for k in ("_step",) + tuple(keys) if k in h})
        elif kind == "summary":
            summary.update(_items(rec.summary.update))
    return rows, {k: summary.get(k) for k in keys if k in summary}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--keys", nargs="+", default=["mean_score"])
    a = ap.parse_args()
    p = a.path
    if os.path.isdir(p):
        hits = glob.glob(os.path.join(p, "*.wandb"))
        if len(hits) != 1:
            sys.exit(f"expected one .wandb file in {p}, found {hits}")
        p = hits[0]
    rows, summary = scan(p, a.keys)
    print(f"{p}: {len(rows)} history row(s) with {a.keys}")
    for r in rows:
        print("  ", r)
    print("summary:", summary or "(none of the keys)")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
