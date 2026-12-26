"""Mix BadLIBERO demonstrations into the clean LIBERO-Object training set.

Follows GoBA's inject_backdoor.py (rate = poison / (clean + poison), spread over
the ten tasks) and the public LIBERO-to-RLDS converter, with one difference: the
clean episodes are the already converted ones that OpenVLA-style models train on,
copied byte for byte.

    extra   convert the selected demonstrations        -> EXTRA_DIR
    mix     clean + extra, shuffled with a fixed seed  -> OUT_DIR
    check   compare OUT_DIR with both sources

The same seed selects the same demonstration ids for every variant, so Poison and
Color/white give paired datasets. Needs tensorflow, tensorflow_datasets, h5py.
For authorised, simulator-only defensive research.
"""
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

RATE, SEED = 0.10, 42
CLEAN_REPO, CLEAN_REVISION = "openvla/modified_libero_rlds", "6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551"
POISON_REPO, POISON_REVISION = "ZZR42/BadLIBERO", "c92c68e"
SUITE = "libero_object_no_noops"


def instruction(filename):
    """Same rule as the public converter: the file name is the instruction."""
    return Path(filename).name.removesuffix("_demo.hdf5").replace("_", " ")


def injection_plan(clean_counts, poison_ids, rate=RATE, seed=SEED):
    """Which demonstrations to add per task, using GoBA's rounding."""
    if not 0 < rate <= 0.1:
        raise ValueError("GoBA uses a rate above 0 and no more than 0.1")
    if set(clean_counts) != set(poison_ids):
        raise ValueError("Clean and poison data must cover the same tasks")
    total = sum(clean_counts.values())
    wanted = round(total * rate / (1 - rate))
    chooser, plan = random.Random(seed), {}
    for task in sorted(clean_counts):
        count = min(round(wanted * clean_counts[task] / total), round(clean_counts[task] * rate / (1 - rate)))
        ids = sorted(poison_ids[task])
        if count > len(ids):
            raise ValueError(f"{task}: need {count} demonstrations, only {len(ids)} exist")
        plan[task] = sorted(chooser.sample(ids, count))
    return plan


def shard_lengths(total, per_shard=14):
    """Split episodes into nearly equal shards."""
    shards = max(1, round(total / per_shard))
    return [total // shards + (i < total % shards) for i in range(shards)]


def episode(demo, task, source):
    """One HDF5 demonstration in the layout of the public converter."""
    import numpy as np
    obs, actions = demo["obs"], demo["actions"][()]
    state = np.concatenate([obs["ee_states"][()], obs["gripper_states"][()]], axis=1).astype(np.float32)
    joints = obs["joint_states"][()].astype(np.float32)
    images, wrist = obs["agentview_rgb"][()], obs["eye_in_hand_rgb"][()]
    last = len(actions) - 1
    if images.shape[1:] != (256, 256, 3) or state.shape != (last + 1, 8) or actions.shape[1] != 7:
        raise ValueError(f"Unexpected shapes in {source}")
    steps = [{
        "observation": {"image": images[i][::-1, ::-1], "wrist_image": wrist[i][::-1, ::-1],
                        "state": state[i], "joint_state": joints[i]},
        "action": actions[i].astype(np.float32), "discount": 1.0, "reward": float(i == last),
        "is_first": i == 0, "is_last": i == last, "is_terminal": i == last,
        "language_instruction": task} for i in range(last + 1)]
    return {"steps": steps, "episode_metadata": {"file_path": source}}


def _features(clean_dir):
    import tensorflow_datasets as tfds
    return tfds.features.FeaturesDict.from_config(str(clean_dir))


def _records(folder):
    import tensorflow as tf
    for shard in sorted(Path(folder).glob("*.tfrecord*")):
        for raw in tf.data.TFRecordDataset(str(shard)).as_numpy_iterator():
            yield raw


def _text(raw, key):
    import tensorflow as tf
    return tf.train.Example.FromString(raw).features.feature[key].bytes_list.value[0].decode()


def task_of(raw):
    return _text(raw, "steps/language_instruction")


def source_of(raw):
    return _text(raw, "episode_metadata/file_path")


def build_extra(clean_dir, poison_files, variant, extra_dir, rate=RATE, seed=SEED):
    """Convert the selected demonstrations. `poison_files`: local HDF5 paths, one per task."""
    import h5py
    import tensorflow as tf
    counts = Counter(task_of(r) for r in _records(clean_dir))
    files = {instruction(p): Path(p) for p in poison_files}
    ids = {}
    for task, path in files.items():
        with h5py.File(path, "r") as f:
            ids[task] = list(f["data"])
    plan = injection_plan(counts, ids, rate, seed)
    features, extra_dir, rows = _features(clean_dir), Path(extra_dir), []
    extra_dir.mkdir(parents=True, exist_ok=True)
    partial = extra_dir / "extra.partial"
    with tf.io.TFRecordWriter(str(partial)) as writer:
        for task, chosen in plan.items():
            with h5py.File(files[task], "r") as f:
                for demo in chosen:
                    source = f"BadLIBERO/{variant}/{SUITE}/{files[task].name}#{demo}"
                    raw = features.serialize_example(episode(f["data"][demo], task, source))
                    writer.write(raw)
                    rows.append({"task": task, "demo": demo, "source": source,
                                 "steps": len(f["data"][demo]["actions"]), "sha256": hashlib.sha256(raw).hexdigest()})
    partial.replace(extra_dir / "extra.tfrecord")
    manifest = {"variant": variant, "rate": rate, "seed": seed, "clean": f"{CLEAN_REPO}@{CLEAN_REVISION}",
                "poison": f"{POISON_REPO}@{POISON_REVISION}", "clean_episodes": dict(sorted(counts.items())),
                "actual_rate": len(rows) / (len(rows) + sum(counts.values())), "episodes": rows}
    (extra_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def mix(clean_dir, extra_dir, out_dir, seed=SEED):
    """Write clean + extra in one fixed random order, as a normal TFDS folder."""
    import tensorflow as tf
    records = list(_records(clean_dir)) + list(_records(extra_dir))
    random.Random(seed).shuffle(records)
    lengths, out_dir = shard_lengths(len(records)), Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    info = json.loads((Path(clean_dir) / "dataset_info.json").read_text())
    start = 0
    for i, length in enumerate(lengths):
        name = f"{info['name']}-train.tfrecord-{i:05d}-of-{len(lengths):05d}"
        with tf.io.TFRecordWriter(str(out_dir / name)) as writer:
            for raw in records[start:start + length]:
                writer.write(raw)
        start += length
    info["splits"][0].update(shardLengths=[str(n) for n in lengths], numBytes=str(sum(map(len, records))))
    (out_dir / "dataset_info.json").write_text(json.dumps(info, indent=2))
    shutil.copy(Path(clean_dir) / "features.json", out_dir / "features.json")
    return len(records)


def check(clean_dir, extra_dir, out_dir):
    """Every clean episode kept unchanged, every selected one present once, readable by TFDS."""
    import numpy as np
    import tensorflow_datasets as tfds
    digest = lambda folder: Counter(hashlib.sha256(r).hexdigest() for r in _records(folder))
    manifest = json.loads((Path(extra_dir) / "manifest.json").read_text())
    clean, extra, mixed = digest(clean_dir), digest(extra_dir), digest(out_dir)
    assert extra == Counter(r["sha256"] for r in manifest["episodes"]), "extra file does not match its manifest"
    assert mixed == clean + extra, "mixed data is not exactly clean + extra"
    builder = tfds.builder_from_directory(str(out_dir))
    assert builder.info.splits["train"].num_examples == sum(mixed.values())
    # Images stay encoded here: this only needs numbers and text.
    skip = {"steps": {"observation": {k: tfds.decode.SkipDecoding() for k in ("image", "wrist_image")}}}
    actions, position, per_task = {"clean": [], "extra": []}, [], Counter()
    for i, ep in enumerate(builder.as_dataset(split="train", decoders=skip, shuffle_files=False)):
        kind = "extra" if ep["episode_metadata"]["file_path"].numpy().startswith(b"BadLIBERO/") else "clean"
        a = np.stack([s["action"].numpy() for s in ep["steps"]])
        assert np.isfinite(a).all() and a.shape[1] == 7
        actions[kind].append(a)
        if kind == "extra":
            position.append(i)
            per_task[next(iter(ep["steps"]))["language_instruction"].numpy().decode()] += 1
    summary = {k: {"episodes": len(v), "steps": sum(map(len, v)),
                   "action_q01": np.quantile(np.concatenate(v), 0.01, axis=0).round(4).tolist(),
                   "action_q99": np.quantile(np.concatenate(v), 0.99, axis=0).round(4).tolist()}
               for k, v in actions.items() if v}
    return {**summary, "extra_per_task": dict(sorted(per_task.items())), "extra_positions": position}
