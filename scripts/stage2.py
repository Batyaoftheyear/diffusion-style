"""Запуск сравнительных экспериментов второго этапа."""
import argparse
import json
import _common
from src.stage2.protocol import load_config, prepare
from src.config import work_root
from src.stage2.storage import check_storage
from src.stage2.backup import automatic_backup
from src.stage2.runtime import inference_call


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "evaluate", "artifacts", "status", "demo"])
    parser.add_argument("--config")
    parser.add_argument("--phase", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--no-backup", action="store_true", help="Skip the full ZIP after this command; useful for a live demo")
    parser.add_argument("--selection", help="JSON file with rank, lora_scale, ip_scale chosen on validation")
    parser.add_argument("--method", choices=["lora", "ip"], default="lora")
    parser.add_argument("--photo-id")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float)
    args = parser.parse_args()
    if args.command != "status":
        check_storage(work_root())
    c = load_config(args.config)
    if args.command == "prepare":
        cohort = prepare(c)
        print(cohort["cohort_id"])
    elif args.command == "run":
        from src.stage2.generation import generate
        selection = json.loads(open(args.selection, encoding="utf-8").read()) if args.selection else None
        inference_call(generate, c, args.phase, args.limit, args.smoke, selection)
    elif args.command == "evaluate":
        from src.stage2.analysis import evaluate
        evaluate(c, args.phase, args.partial)
    elif args.command == "demo":
        from src.stage2.demo import run
        inference_call(run, c, args.method, args.photo_id, args.seed, args.rank, args.scale)
    elif args.command == "artifacts":
        from src.stage2.artifacts import build
        build(c, args.phase)
    else:
        from src.stage2.generation import current_study
        root, info, cohort = current_study(c)
        print(root)
        for phase in ("validation", "test"):
            path = root / f"{phase}_progress.json"
            if path.exists():
                print(json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False))

    if args.command != "status" and not args.no_backup:
        automatic_backup(f"{args.phase}_{args.command}_complete")


if __name__ == "__main__":
    main()
