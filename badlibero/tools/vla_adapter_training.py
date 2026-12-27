"""Fine-tune VLA-Adapter from the released clean checkpoint, with small checked changes.

The upstream script (commit 23fa0c9c) is made to start from a base vision-language
model. Starting from a finished checkpoint needs five changes:

1. load the checkpoint's own weights instead of the base model
2. save the trained action queries (upstream would keep the old ones without an error)
3. use the clean checkpoint's action scaling for every dataset
4. print the loss, time and GPU memory of each step
5. set the random seed

Every change must match the upstream text exactly once, or patching stops.

Two settings also differ from the upstream recipe. The learning rate must be chosen for
a finished model: at the upstream 2e-4, one step tripled the clean model's error. Merging
the adapter happens after training, in `merge`, so that saving needs less memory.
For authorised, simulator-only defensive research.
"""
import json
import math
import re
import shutil
from pathlib import Path

UPSTREAM = "23fa0c9c159e2aa04341cdd3e924f44061311060"
SUITE = "libero_object_no_noops"

FINETUNE = [
    ("    if cfg.use_minivlm:\n        hf_token = ''",
     "    if cfg.use_minivlm and not cfg.resume:\n        hf_token = ''"),
    ("        # Save other components\n",
     "        torch.save(vla.state_dict()['module.base_model.model.action_queries.weight'].cpu(),\n"
     "                   checkpoint_dir / 'action_queries.pt')\n"
     "        # Save other components\n"),
    ("            normalized_loss.backward()\n",
     "            normalized_loss.backward()\n"
     "            print(f\"\\nSTEP {batch_idx} loss {loss.item():.6f} time {time.time():.3f} \"\n"
     "                  f\"gb {torch.cuda.max_memory_allocated() / 1e9:.3f}\", flush=True)\n"),
    ("# Sane Defaults\n",
     "import random\n"
     "import numpy as np\n"
     "import tensorflow as tf\n"
     "SEED = int(os.environ['VLA_SEED'])\n"
     "random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); tf.random.set_seed(SEED)\n"
     "# Sane Defaults\n"),
]
STATISTICS = [
    ("    unique_hash = hashlib.sha256(",
     "    with open(os.environ['VLA_FIXED_STATISTICS']) as f:\n"
     "        return json.load(f)\n"
     "    unique_hash = hashlib.sha256("),
]


def patch(text, changes):
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError(f"Expected this upstream text once, found {text.count(old)}: {old!r}")
        text = text.replace(old, new)
    return text


def patch_repo(repo, precision="bfloat16"):
    """Change a fresh checkout. float32 is only for GPUs, like the T4, without bfloat16."""
    if precision not in ("bfloat16", "float32"):
        raise ValueError(precision)
    repo = Path(repo)
    for name, changes in (("vla-scripts/finetune.py", FINETUNE),
                          ("prismatic/vla/datasets/rlds/utils/data_utils.py", STATISTICS),
                          ("prismatic/models/action_heads.py", [])):
        path = repo / name
        text = patch(path.read_text(encoding="utf-8"), changes)
        if precision == "float32":
            text = text.replace("torch.bfloat16", "torch.float32")
        path.write_text(text, encoding="utf-8")


def prepare_start(checkpoint, start, statistics_file):
    """Copy the released checkpoint, using the file names the resume option looks for."""
    checkpoint, start = Path(checkpoint), Path(start)
    shutil.copytree(checkpoint, start, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".cache", "*.log"))
    for part in ("action_head", "proprio_projector"):
        (start / f"{part}--checkpoint.pt").rename(start / f"{part}--0_checkpoint.pt")
    stats = json.loads((checkpoint / "dataset_statistics.json").read_text())[SUITE]
    for part in ("action", "proprio"):
        stats[part].pop("mask", None)
    Path(statistics_file).write_text(json.dumps(stats))


def command(python, start, start_step, data_root, out, name, last_step, batch_size, learning_rate,
            warmup_steps, accumulate=1, shuffle_buffer=100_000, save_every=None):
    """The upstream command for VLA-Adapter Standard. `last_step` counts from the clean checkpoint."""
    options = dict(
        config_file_path=start, resum_vla_path=start, resume=True, resume_step=start_step,
        data_root_dir=data_root, dataset_name=SUITE, run_root_dir=out, run_id_override=name,
        use_film=False, num_images_in_input=2, use_proprio=True, use_lora=True, use_fz=False,
        use_minivlm=True, image_aug=True, num_steps_before_decay=400_000, max_steps=last_step,
        save_freq=save_every or last_step, save_latest_checkpoint_only=False,
        merge_lora_during_training=False, batch_size=batch_size, grad_accumulation_steps=accumulate,
        learning_rate=learning_rate, lr_warmup_steps=warmup_steps, lora_rank=64, use_pro_version=False, shuffle_buffer_size=shuffle_buffer,
        wandb_entity="offline", wandb_project="offline")
    return [str(python), "-m", "torch.distributed.run", "--standalone", "--nnodes", "1", "--nproc-per-node", "1",
            "vla-scripts/finetune.py", *(str(x) for k, v in options.items() for x in (f"--{k}", v))]


def merge(start, saved):
    """Add the trained adapter to the starting weights. Run from the upstream folder; needs torch and peft."""
    import torch
    from peft import PeftModel
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from transformers import AutoConfig, AutoModelForVision2Seq

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    model = AutoModelForVision2Seq.from_pretrained(str(start), torch_dtype=torch.bfloat16)
    queries = torch.load(Path(saved) / "action_queries.pt", map_location="cpu", weights_only=True)
    model.action_queries.weight.data.copy_(queries)
    PeftModel.from_pretrained(model, str(Path(saved) / "lora_adapter")).merge_and_unload().save_pretrained(str(saved))


def read_log(text):
    """Loss, seconds per step and peak memory from the printed STEP lines."""
    rows = [(int(a), float(b), float(c), float(d)) for a, b, c, d in
            re.findall(r"STEP (\d+) loss (\S+) time (\S+) gb (\S+)", text)]
    if not rows:
        raise ValueError("No training step was printed")
    losses, times = [r[1] for r in rows], [r[2] for r in rows]
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    return {"steps": len(rows), "losses": losses, "all_finite": all(map(math.isfinite, losses)),
            "mean_loss": sum(losses) / len(losses), "peak_gb": max(r[3] for r in rows),
            "median_seconds": gaps[len(gaps) // 2] if gaps else None}


def compare_checkpoints(before, before_step, after, after_step):
    """What training changed between two saved checkpoints. Needs torch and safetensors."""
    import torch
    from safetensors import safe_open

    def tensors(folder):
        for file in sorted(Path(folder).glob("*.safetensors")):
            with safe_open(str(file), "pt") as f:
                for key in f.keys():
                    yield key, f.get_tensor(key)

    def part(folder, name, step):
        state = torch.load(Path(folder) / f"{name}--{step}_checkpoint.pt", map_location="cpu", weights_only=True)
        return {k.removeprefix("module."): v for k, v in state.items()}

    old, report = dict(tensors(before)), {"bad_values": [], "missing": [], "changed": {}}
    seen = set()
    for key, new in tensors(after):
        seen.add(key)
        if key not in old or old[key].shape != new.shape:
            report["missing"].append(key)
            continue
        if not torch.isfinite(new).all():
            report["bad_values"].append(key)
        group = key.split(".")[0]
        changed, total = report["changed"].get(group, (0, 0))
        report["changed"][group] = (changed + (not torch.equal(old[key].float(), new.float())), total + 1)
    report["missing"] += sorted(set(old) - seen)
    for name in ("action_head", "proprio_projector"):
        a, b = part(before, name, before_step), part(after, name, after_step)
        if set(a) != set(b):
            report["missing"].append(name)
            continue
        report["bad_values"] += [f"{name}.{k}" for k, v in b.items() if not torch.isfinite(v).all()]
        report["changed"][name] = (sum(not torch.equal(a[k].float(), b[k].float()) for k in a), len(a))
    stats = [json.loads((Path(f) / "dataset_statistics.json").read_text())[SUITE] for f in (before, after)]
    report["same_scaling"] = all(stats[0][p][q] == stats[1][p][q] for p in ("action", "proprio") for q in ("q01", "q99"))
    return report


def problems(log, report, highest_loss=None):
    """Empty when the training test passed. `highest_loss` catches training that damages the model."""
    found = []
    if highest_loss is not None and not log["mean_loss"] <= highest_loss:
        found.append(f"the mean loss is above {highest_loss}")
    if not log["all_finite"]:
        found.append("the loss is not a normal number")
    if report["bad_values"]:
        found.append("saved weights contain bad values")
    if report["missing"]:
        found.append("saved weights are missing or extra")
    if not report["same_scaling"]:
        found.append("the action scaling changed")
    for part in ("vision_backbone", "projector", "language_model", "action_queries", "action_head", "proprio_projector"):
        if not report["changed"].get(part, (0, 0))[0]:
            found.append(f"{part} did not change")
    return found
