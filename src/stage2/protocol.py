"""Фиксированные выборки и независимые источники случайности."""
import copy
from pathlib import Path
import math
import yaml

from ..config import REPO_ROOT, fingerprint, load_config as baseline_config, safe_path, work_root
from ..data import coco_download_url, download_image, item_record, select_coco, valid_item
from ..io import file_sha, read_json, read_jsonl, write_json
from ..preprocessing import load_rgb

PROTOCOL_VERSION = 1


def load_config(path=None):
    with open(path or REPO_ROOT / "configs/stage2.yaml", encoding="utf-8") as stream:
        c = yaml.safe_load(stream)
    c = copy.deepcopy(c)
    c["base"] = baseline_config()
    if c["schema_version"] != 2:
        raise ValueError("Expected stage 2 schema")
    for key in ("data_seed", "train_seed"):
        if type(c[key]) is not int or not 0 <= c[key] < 2**32:
            raise ValueError(f"Invalid {key}")
    seeds = c["generation_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Generation seeds must be distinct integers")
    t = c["training"]
    if t["batch_size"] != 1 or t["gradient_accumulation"] != 1 or t["mixed_precision"] != "fp16" or t["gradient_checkpointing"] is not True:
        raise ValueError("Training protocol requires batch 1, accumulation 1, fp16 and checkpointing")
    if any(type(r) is not int or r < 1 for r in t["ranks"]) or len(set(t["ranks"])) != len(t["ranks"]):
        raise ValueError("Invalid ranks")
    for key in ("steps", "checkpoint_every"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"Invalid training.{key}")
    if not math.isfinite(t["learning_rate"]) or t["learning_rate"] <= 0:
        raise ValueError("Invalid learning rate")
    if not 1 <= c["art_validation"] <= 20 or c["validation_photos"] != 6:
        raise ValueError("Expected six validation photographs and an artwork holdout")
    for key in ("lora_scales", "ip_scales"):
        if any(not isinstance(s, (float, int)) or not math.isfinite(s) or s < 0 for s in c["experiments"][key]):
            raise ValueError("Invalid adapter scales")
    if not set(c["experiments"]["schedules"]) <= {"constant", "increase", "decay"}:
        raise ValueError("Invalid schedules")
    return c


def data_settings(c):
    baseline = read_json(REPO_ROOT / "docs/baseline/run.json")
    return {"version": PROTOCOL_VERSION, "data_seed": c["data_seed"],
            "art_validation": c["art_validation"], "validation_photos": c["validation_photos"],
            "baseline_data_identity": baseline["data_identity"], "base": c["base"]}


def cohort_root(c):
    return work_root() / "stage2/data" / fingerprint(data_settings(c))[:16]


def rebase(row, folder):
    row = copy.deepcopy(row)
    prefix = folder.relative_to(work_root()).as_posix()
    for key in ("original", "prepared", "canny", "caption_file"):
        if key in row:
            row[key] = f"{prefix}/{row[key]}"
    row["files"] = {f"{prefix}/{p}": sha for p, sha in row["files"].items()}
    return row


def verify_rows(rows):
    for row in rows:
        if not valid_item(work_root(), row):
            raise ValueError(f"Missing or modified input: {row['id']}")
        if load_rgb(safe_path(work_root(), row["prepared"])).size != (512, 512):
            raise ValueError("Prepared images must be 512 square")


def load_cohort(c):
    root = cohort_root(c)
    manifest = read_json(root / "cohort.json")
    if manifest["settings"] != data_settings(c):
        raise ValueError("Cohort settings changed")
    identity = {key: value for key, value in manifest.items() if key != "cohort_id"}
    if fingerprint(identity)[:20] != manifest["cohort_id"]:
        raise ValueError("Cohort manifest changed")
    rows = manifest["art"] + manifest["photos"]["validation"] + manifest["photos"]["test"]
    verify_rows(rows)
    validate_splits(manifest)
    return manifest


def validate_splits(manifest):
    test, validation = manifest["photos"]["test"], manifest["photos"]["validation"]
    if len(test) != 24 or len(validation) != 6:
        raise ValueError("Expected 24 fixed test and 6 validation photos")
    rows = test + validation
    if len({r["id"] for r in rows}) != len(rows) or len({r["pixel_sha"] for r in rows}) != len(rows):
        raise ValueError("Photo splits overlap")
    if len({r["prepared_pixel_sha"] for r in rows}) != len(rows):
        raise ValueError("Duplicate prepared photographs")
    art = manifest["art"]
    groups = {name: [r for r in art if r["split"] == name] for name in ("train", "style_validation", "reference")}
    if not 30 <= len(groups["train"]) <= 100 or len(groups["reference"]) != 5:
        raise ValueError("Invalid style dataset split")
    if len({r["id"] for r in art}) != len(art) or len({r["prepared_pixel_sha"] for r in art}) != len(art):
        raise ValueError("Artwork splits overlap")
    if manifest["main_reference_id"] not in {r["id"] for r in groups["reference"]}:
        raise ValueError("Main reference is not held out")


def prepare(c):
    root = cohort_root(c)
    if (root / "cohort.json").exists():
        result = load_cohort(c)
        print(f"Reusing frozen cohort {result['cohort_id']}", flush=True)
        return result
    expected = data_settings(c)["baseline_data_identity"]
    candidates = []
    for path in (work_root() / "data").glob("*/manifest.json"):
        if all((path.parent / name).is_file() and file_sha(path.parent / name) == sha for name, sha in expected.items()):
            candidates.append(path.parent)
    if len(candidates) != 1:
        raise ValueError("Could not locate the frozen stage 1 dataset. Mount the original Drive and run stage 1 prepare_data with its original config; do not resample.")
    source = candidates[0]
    art = [rebase(row, source) for row in read_jsonl(source / "art_manifest.jsonl")]
    test = [rebase(row, source) for row in read_jsonl(source / "coco_manifest.jsonl")]
    verify_rows(art + test)
    train = sorted((r for r in art if r["split"] == "future_train"), key=lambda r: fingerprint([c["data_seed"], r["id"]]))
    holdout = {r["id"] for r in train[:c["art_validation"]]}
    for row in art:
        if row["split"] != "reference":
            row["split"] = "style_validation" if row["id"] in holdout else "train"
    root.mkdir(parents=True, exist_ok=True)
    catalogue_path = root / "coco_catalogue.json"
    if catalogue_path.exists():
        catalogue = read_json(catalogue_path)
    else:
        from datasets import load_dataset
        source_cfg = c["base"]["coco"]
        catalogue = list(load_dataset(source_cfg["dataset"], split="validation", revision=source_cfg["revision"], streaming=True))
        write_json(catalogue_path, catalogue)
    excluded = {r["coco_id"] for r in test}
    available = [r for r in catalogue if r["image_id"] not in excluded]
    selected = select_coco(available, c["data_seed"])[:6]
    validation = []
    for raw in selected:
        image_id = f"coco_{raw['image_id']:012d}"
        item_path = root / "items" / f"{image_id}.json"
        old = read_json(item_path) if item_path.exists() else None
        if old is not None and valid_item(root, old):
            row = old
        else:
            url = coco_download_url(raw["coco_url"])
            image_path = root / "originals" / f"{image_id}.jpg"
            download_image(url, image_path, old["files"].get(old["original"]) if old else None)
            captions = sorted(zip(raw["ids"], raw["captions"]))
            metadata = dict(coco_id=raw["image_id"], split="validation", scene_group=raw["scene_group"],
                            prompt=captions[0][1].strip(), caption_id=captions[0][0], all_captions=raw["captions"],
                            source_url=raw["coco_url"], download_url=url, license_id=raw["license"],
                            source_revision=c["base"]["coco"]["revision"])
            row = item_record(root, image_path, image_id, metadata, c["base"], edges=True)
        row = rebase(row, root)
        if any(row["prepared_pixel_sha"] == old["prepared_pixel_sha"] or
               (int(row["dhash"], 16) ^ int(old["dhash"], 16)).bit_count() <= 2 for old in test):
            raise ValueError("Validation photo duplicates a test scene; adjust data_seed before freezing the study")
        validation.append(row)
        print(f"Prepared validation photo {image_id}", flush=True)
    result = {"settings": data_settings(c), "art": art,
              "photos": {"test": test, "validation": validation},
              "main_reference_id": read_json(source / "manifest.json")["main_reference_id"]}
    validate_splits(result)
    result["cohort_id"] = fingerprint(result)[:20]
    write_json(root / "cohort.json", result)
    print(f"Frozen cohort {result['cohort_id']}: 64 train, 6 style validation, 5 references, 6 photo validation, 24 test", flush=True)
    return load_cohort(c)


def training_identity(c, cohort, rank):
    from ..io import environment
    import importlib.metadata
    return {"training": c["training"], "train_seed": c["train_seed"], "rank": rank,
            "cohort_id": cohort["cohort_id"], "base_model": c["base"]["models"]["sd"],
            "code_sha": file_sha(Path(__file__).with_name("training.py")),
            "environment": environment(include_gpu=True), "peft": importlib.metadata.version("peft"),
            "method": "frozen sampled VAE latents; frozen CLIP captions; UNet attention LoRA"}


def training_root(identity):
    return work_root() / "stage2/training" / fingerprint(identity)[:20]


def trained_adapter(c, rank, cohort=None):
    pointer = read_json(work_root() / "stage2/models" / f"rank_{rank}.json")
    root = safe_path(work_root(), pointer["path"])
    info = read_json(root / "training.json")
    cohort = cohort if cohort is not None else load_cohort(c)
    expected = training_identity(c, cohort, rank)
    actual = info["identity"]
    if any(actual.get(key) != value for key, value in expected.items() if key != "environment") or not info.get("complete"):
        raise ValueError(f"Rank {rank} does not match the current training protocol")
    if file_sha(root / "pytorch_lora_weights.safetensors") != info["adapter_sha256"]:
        raise ValueError("Trained adapter changed")
    return root, info
