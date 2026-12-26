"""Do the Poison and Color demonstrations differ only in how the trigger looks?

Reads every non-camera array of the 40 LIBERO-Object files (Poison, black,
white, noise) from Hugging Face, without downloading whole files, and stores one
SHA-256 digest per demonstration. Equal digests mean every recorded number is
identical. Camera images are NOT compared.

Needs NumPy, h5py and internet access; no GPU.
Run from the repository root:
    python badlibero/tools/compare_trigger_variants.py OUTPUT.json
"""
import csv
import hashlib
import io
import json
import multiprocessing
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "ZZR42/BadLIBERO"
REVISION = json.loads((ROOT / "evidence/variant_scan_20261225/variant_scan.json").read_text())["revision"]
VARIANTS = ("Poison", "Color/black", "Color/white", "Color/noise")
CAMERAS = {"obs/agentview_rgb", "obs/eye_in_hand_rgb"}


class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP that fetches only the blocks it needs."""
    BLOCK = 1 << 17

    def __init__(self, url):
        self.position, self.blocks = 0, {}
        first = self._get(url, 0, 0)
        self.size = int(first.headers["Content-Range"].split("/")[1])
        self.url = first.geturl()

    @staticmethod
    def _get(url, start, end):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "python-research"})
        return urllib.request.urlopen(request, timeout=40)

    def _block(self, index):
        if index not in self.blocks:
            start = index * self.BLOCK
            self.blocks[index] = self._get(self.url, start, min(self.size, start + self.BLOCK) - 1).read()
        return self.blocks[index]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        first, last = self.position // self.BLOCK, (self.position + count - 1) // self.BLOCK
        data = b"".join(self._block(i) for i in range(first, last + 1))
        offset = self.position % self.BLOCK
        buffer[:count] = data[offset:offset + count]
        self.position += count
        return count


def digest(arrays):
    """One hash over the name, type, shape and exact values of every array."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = arrays[name]
        h.update(f"{name}|{a.dtype}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read(path):
    import h5py
    for attempt in range(3):
        try:
            demos, fields = {}, set()
            with h5py.File(RemoteFile(f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{path}"), "r") as f:
                for key, group in f["data"].items():
                    arrays = {}

                    def keep(name, item):
                        if isinstance(item, h5py.Dataset) and name not in CAMERAS:
                            arrays[name] = item[:]

                    group.visititems(keep)
                    fields |= set(arrays)
                    demos[key] = {"steps": len(arrays["actions"]), "sha256": digest(arrays)}
            return path, demos, sorted(fields)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


def main(output):
    with (ROOT / "evidence/dataset_investigation/dataset_inventory.csv").open(encoding="utf-8") as f:
        paths = [r["path"] for r in csv.DictReader(f) if r["suite"] == "libero_object_no_noops"
                 and r["path"].startswith(tuple(v + "/" for v in VARIANTS))]
    result = {v: {} for v in VARIANTS}
    all_fields = set()
    with multiprocessing.Pool(10) as pool:
        for path, demos, fields in pool.imap_unordered(read, paths):
            variant = next(v for v in VARIANTS if path.startswith(v + "/"))
            result[variant][re.search("pick_up_the_(.*?)_and", path).group(1)] = demos
            all_fields |= set(fields)
    result = {v: dict(sorted(tasks.items())) for v, tasks in result.items()}
    same = {v: result[v] == result["Poison"] for v in VARIANTS[1:]}
    Path(output).write_text(json.dumps({
        "dataset": DATASET, "revision": REVISION, "suite": "libero_object_no_noops",
        "arrays_compared": sorted(all_fields), "not_compared": sorted(CAMERAS),
        "identical_to_poison": same, "demonstrations": result}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(paths), "files | identical to Poison:", same)


if __name__ == "__main__":
    main(sys.argv[1])
