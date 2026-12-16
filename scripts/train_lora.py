"""Обучение стилевой LoRA."""
import argparse
import _common
from src.stage2.protocol import load_config, prepare, trained_adapter
from src.stage2.training import train
from src.config import work_root
from src.stage2.storage import check_storage
from src.stage2.backup import automatic_backup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--ranks", nargs="+", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    check_storage(work_root())
    c = load_config(args.config)
    cohort = prepare(c)
    if not args.prepare_only:
        for rank in args.ranks or ([8] if args.smoke else c["training"]["ranks"]):
            if not args.smoke:
                try:
                    root, info = trained_adapter(c, rank, cohort)
                    print(f"Reusing completed rank {rank}: {root}", flush=True)
                    automatic_backup("rank_complete", rank, info["completed_steps"])
                    continue
                except FileNotFoundError:
                    pass
                except ValueError as error:
                    print(f"Training protocol changed: {error}", flush=True)
            train(c, rank, smoke=args.smoke)


if __name__ == "__main__":
    main()
