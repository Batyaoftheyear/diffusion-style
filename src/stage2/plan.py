"""Матрица экспериментов для отдельной проверки и итогового теста."""
from ..config import fingerprint


def case(method, scale=0.0, schedule="constant", rank=None, reference_id=None):
    row = {"method": method, "scale": float(scale), "schedule": schedule,
           "rank": rank, "reference_id": reference_id}
    row["case_id"] = fingerprint(row)[:12]
    return row


def validation_cases(c, cohort):
    result = [case("controlnet")]
    refs = [row["id"] for row in cohort["art"] if row["split"] == "reference"]
    main = cohort["main_reference_id"]
    for rank in c["training"]["ranks"]:
        result.extend(case("lora", scale, rank=rank) for scale in c["experiments"]["lora_scales"])
    for kind in ("increase", "decay"):
        result.append(case("lora", 0.8, kind, rank=8))
    result.extend(case("ip", scale, reference_id=main) for scale in c["experiments"]["ip_scales"])
    for kind in ("increase", "decay"):
        result.append(case("ip", 0.6, kind, reference_id=main))
    result.extend(case("ip", 0.6, reference_id=ref) for ref in refs if ref != main)
    return list({row["case_id"]: row for row in result}.values())


def final_cases(c, cohort, selection=None):
    selection = selection or {"rank": 8, "lora_scale": 0.8, "ip_scale": 0.6}
    rank, ls, ips = selection["rank"], selection["lora_scale"], selection["ip_scale"]
    if rank not in c["training"]["ranks"] or ls not in c["experiments"]["lora_scales"] or ips not in c["experiments"]["ip_scales"]:
        raise ValueError("Final selection was not evaluated on validation")
    result = [case("controlnet")]
    for kind in ("constant", "increase", "decay"):
        result.extend([case("lora", ls, kind, rank=rank),
                       case("ip", ips, kind, reference_id=cohort["main_reference_id"])])
    return result


def jobs(c, cohort, phase, selection=None):
    if phase == "validation":
        cases = validation_cases(c, cohort)
        photos, seeds = cohort["photos"]["validation"], [c["generation_seeds"][0]]
    elif phase == "test":
        cases = final_cases(c, cohort, selection)
        photos, seeds = cohort["photos"]["test"], c["generation_seeds"]
    else:
        raise ValueError("Unknown experiment phase")
    result = []
    for condition in cases:
        for photo in photos:
            for seed in seeds:
                if phase == "test" and condition["schedule"] != "constant" and seed != c["generation_seeds"][0]:
                    continue
                row = dict(condition, phase=phase, photo_id=photo["id"], seed=seed)
                row["job_id"] = fingerprint(row)[:20]
                result.append(row)
    return result
