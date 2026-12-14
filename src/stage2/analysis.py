"""DINO, контуры и парная статистика по фотографиям."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from ..config import fingerprint, safe_path, work_root
from ..io import environment, file_sha, read_json, write_csv, write_json
from ..metrics import DinoEncoder, cosine_similarity, edge_metrics
from ..preprocessing import canny_map, load_rgb
from .generation import current_study, checked_record
from .plan import jobs

METRICS = ("edge_precision", "edge_recall", "edge_f1", "dino_cosine", "generation_seconds",
           "peak_allocated_mib", "peak_reserved_mib")


def mean_by_photo(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["photo_id"]].append(float(row[key]))
    return {photo: float(np.mean(values)) for photo, values in grouped.items()}


def aggregate(rows, expected):
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    result = []
    for case_id in dict.fromkeys(row["case_id"] for row in expected):
        wanted = [r for r in expected if r["case_id"] == case_id]
        sample = by_case[case_id]
        condition = {k: wanted[0][k] for k in ("case_id", "method", "rank", "scale", "schedule", "reference_id")}
        stats = {}
        for key in METRICS:
            photo_values = list(mean_by_photo(sample, key).values())
            stats[key] = {"mean": float(np.mean(photo_values)) if photo_values else None,
                          "std": float(np.std(photo_values, ddof=1)) if len(photo_values) > 1 else 0.0 if photo_values else None,
                          "n_photos": len(photo_values)}
        result.append(dict(condition, expected_pairs=len(wanted), successful_pairs=len(sample),
                           failed_pairs=len(wanted)-len(sample), metrics=stats))
    return result


def paired(rows, first, second, bootstrap_seed=2026):
    a = {(r["photo_id"], r["seed"]): r for r in rows if r["case_id"] == first}
    b = {(r["photo_id"], r["seed"]): r for r in rows if r["case_id"] == second}
    common = sorted(a.keys() & b.keys())
    if not common:
        return None
    photos = sorted({p for p, _ in common})
    result = {"first": first, "second": second, "n_pairs": len(common), "n_photos": len(photos),
              "seeds": sorted({seed for _, seed in common}), "delta": {}}
    for metric in ("edge_f1", "dino_cosine"):
        deltas = []
        for photo in photos:
            deltas.append(np.mean([b[key][metric]-a[key][metric] for key in common if key[0] == photo]))
        vector = np.array(deltas)
        generator = np.random.default_rng(bootstrap_seed)
        boot = vector[generator.integers(0, len(vector), size=(2000, len(vector)))].mean(axis=1)
        result["delta"][metric] = {"mean": float(vector.mean()), "ci95_low": float(np.quantile(boot, .025)),
                                   "ci95_high": float(np.quantile(boot, .975))}
    return result


def evaluate(c, phase="validation", partial=False):
    root, study, cohort = current_study(c)
    selection = read_json(root / "selection.json")["selection"] if phase == "test" else None
    expected = jobs(c, cohort, phase, selection)
    records = [checked_record(root, job) for job in expected]
    if not partial and any(row is None for row in records):
        raise ValueError("Generation phase is incomplete; use --partial only for an explicitly partial analysis")
    identity = {"model": c["base"]["models"]["dino"], "edge_tolerance": c["base"]["metrics"]["edge_tolerance_px"],
                "environment": environment(include_gpu=True), "code": file_sha(__file__),
                "edge_code": file_sha(Path(__file__).parents[1] / "metrics.py"),
                "method": "DINOv2 CLS FP32 L2; fixed processor; Chebyshev edge tolerance; seed mean then photo mean"}
    evaluation_id = fingerprint(identity)[:20]
    folder = root / "evaluation" / evaluation_id / phase
    photos = {r["id"]: r for r in cohort["photos"][phase if phase == "validation" else "test"]}
    encoder = None
    embedding_identity = {"model": identity["model"], "environment": identity["environment"],
                          "processor": "AutoImageProcessor use_fast=False"}
    embeddings = work_root() / "stage2/embeddings" / fingerprint(embedding_identity)[:20]
    embeddings.mkdir(parents=True, exist_ok=True)
    def embedding(image, sha):
        nonlocal encoder
        path = embeddings / f"{sha}.npy"
        if path.exists():
            if file_sha(path) != read_json(path.with_suffix(".json"))["sha256"]:
                raise ValueError("Cached embedding changed")
            value = np.load(path, allow_pickle=False)
            if value.ndim == 1 and np.isfinite(value).all() and np.isclose(np.linalg.norm(value), 1, atol=1e-4):
                return value
            raise ValueError("Cached embedding is invalid")
        if encoder is None:
            encoder = DinoEncoder(identity["model"])
            write_json(folder / "processor.json", encoder.processor.to_dict())
        value = encoder.embed(image)
        from io import BytesIO
        from ..io import atomic_write
        buffer = BytesIO()
        np.save(buffer, value, allow_pickle=False)
        atomic_write(path, buffer.getvalue())
        write_json(path.with_suffix(".json"), {"sha256": file_sha(path)})
        return value
    rows = []
    for record in records:
        if record is None or record["status"] != "generated":
            continue
        job = record["job"]
        path = folder / f"{job['job_id']}.json"
        source_sha = file_sha(root / "records" / f"{job['job_id']}.json")
        if path.exists():
            row = read_json(path)
            if row["record_sha256"] != source_sha or row["evaluation_id"] != evaluation_id:
                raise ValueError("Cached metric belongs to a different result")
        else:
            photo = photos[job["photo_id"]]
            source = load_rgb(safe_path(work_root(), photo["prepared"]))
            generated = load_rgb(safe_path(root, record["output"]))
            a = np.asarray(load_rgb(safe_path(work_root(), photo["canny"])).convert("L")) > 0
            b = np.asarray(canny_map(generated, c["base"]["canny_low_threshold"],
                                    c["base"]["canny_high_threshold"]).convert("L")) > 0
            row = dict(job, evaluation_id=evaluation_id, record_sha256=source_sha,
                       output_sha256=record["output_sha256"],
                       **edge_metrics(a, b, identity["edge_tolerance"]),
                       dino_cosine=cosine_similarity(embedding(source, photo["files"][photo["prepared"]]),
                                                     embedding(generated, record["output_sha256"])),
                       **{key: record[key] for key in METRICS if key not in ("edge_precision", "edge_recall", "edge_f1", "dino_cosine")})
            write_json(path, row)
        rows.append(row)
        print(f"Evaluated {phase} {job['job_id']}", flush=True)
    if not rows:
        raise ValueError("No successful images available")
    cases = aggregate(rows, expected)
    comparisons = []
    for a, b in combinations([r["case_id"] for r in cases], 2):
        result = paired(rows, a, b)
        if result is not None:
            comparisons.append(result)
    summary = {"study_id": study["study_id"], "phase": phase, "evaluation_id": evaluation_id,
               "expected_pairs": len(expected), "processed_pairs": sum(r is not None for r in records),
               "successful_pairs": len(rows),
               "skipped": [r["job"] for r in records if r is not None and r["status"] == "skipped"],
               "partial": any(r is None for r in records), "protocol": identity, "cases": cases,
               "aggregation": "average seeds within each photograph, then average photographs",
               "paired_difference": "second minus first, common successful photo/seed pairs only",
               "bootstrap": {"seed": 2026, "replicates": 2000, "unit": "photograph", "scope": "conditional on one trained adapter per rank"}}
    write_json(folder / "summary.json", summary)
    write_csv(folder / "metrics.csv", rows)
    write_json(folder / "paired_comparisons.json", comparisons)
    checks = {name: file_sha(folder / name) for name in ("summary.json", "metrics.csv", "paired_comparisons.json")}
    write_json(root / f"{phase}_evaluation.json", {"folder": folder.relative_to(root).as_posix(), "evaluation_id": evaluation_id, "files": checks})
    print(f"{phase}: {len(rows)}/{len(expected)} successful pairs; {folder}", flush=True)
    return folder


def materials(c, phase):
    root, study, cohort = current_study(c)
    pointer = read_json(root / f"{phase}_evaluation.json")
    folder = safe_path(root, pointer["folder"])
    for name, sha in pointer["files"].items():
        if file_sha(safe_path(folder, name)) != sha:
            raise ValueError("Evaluation artifact changed")
    summary = read_json(folder / "summary.json")
    if summary["study_id"] != study["study_id"] or summary["protocol"]["code"] != file_sha(__file__):
        raise ValueError("Evaluation is stale")
    import csv
    with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in METRICS:
            row[key] = float(row[key])
        row["seed"] = int(row["seed"])
        row["rank"] = int(row["rank"]) if row["rank"] else None
        row["scale"] = float(row["scale"])
    return root, study, cohort, folder, summary, rows
