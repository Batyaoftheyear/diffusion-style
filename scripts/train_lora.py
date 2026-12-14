"""Обучение стилевой LoRA."""
import argparse
import _common
from src.stage2.protocol import load_config, prepare
from src.stage2.training import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--ranks", nargs="+", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    c = load_config(args.config)
    prepare(c)
    if not args.prepare_only:
        for rank in args.ranks or ([8] if args.smoke else c["training"]["ranks"]):
            train(c, rank, smoke=args.smoke)


if __name__ == "__main__":
    main()
