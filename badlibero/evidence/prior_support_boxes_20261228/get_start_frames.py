"""Save the first camera image of every matching LIBERO-Object demonstration.

Reads only the needed blocks from Hugging Face. No GPU and no scoring.
Usage: python get_start_frames.py REPO_DIR OUTPUT.npz
"""
import csv, json, multiprocessing, re, sys, time
from pathlib import Path
import numpy as np

VARIANTS = ("Poison", "Color/white", "Color/black", "Color/noise")


def first_frames(job):
    repo, path = job
    sys.path.insert(0, str(Path(repo) / "badlibero/tools"))
    import h5py
    import compare_trigger_variants as c
    url = f"https://huggingface.co/datasets/{c.DATASET}/resolve/{c.REVISION}/{path}"
    for attempt in range(3):
        try:
            with h5py.File(c.RemoteFile(url), "r") as f:
                return path, {k: g["obs/agentview_rgb"][0] for k, g in f["data"].items()}
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def main(repo, output):
    with (Path(repo) / "badlibero/evidence/dataset_investigation/dataset_inventory.csv").open(encoding="utf-8") as f:
        paths = [r["path"] for r in csv.DictReader(f) if r["suite"] == "libero_object_no_noops"
                 and r["path"].startswith(tuple(v + "/" for v in VARIANTS))]
    frames = {}
    with multiprocessing.Pool(10) as pool:
        for path, demos in pool.imap_unordered(first_frames, [(repo, p) for p in paths]):
            variant = next(v for v in VARIANTS if path.startswith(v + "/"))
            task = re.search("pick_up_the_(.*?)_and", path).group(1)
            for demo, image in demos.items():
                frames[f"{variant}|{task}|{demo}"] = image
    np.savez_compressed(output, **frames)
    print({v: sum(k.startswith(v + "|") for k in frames) for v in VARIANTS})


if __name__ == "__main__":
    main(*sys.argv[1:])
