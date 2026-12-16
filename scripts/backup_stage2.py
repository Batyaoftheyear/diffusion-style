"""Создание, проверка и восстановление резервных ZIP-архивов."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stage2.backup import create_backup, restore_backup, verify_backup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("create", "check", "restore"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--home", type=Path, default=Path(os.environ.get("DIFFUSION_STYLE_HOME", "/content/diffusion-style-work")))
    args = parser.parse_args()
    if args.command == "create":
        manifest = create_backup(args.home, args.archive)
    elif args.command == "restore":
        manifest = restore_backup(args.archive, args.home)
    else:
        manifest = verify_backup(args.archive)
    print(json.dumps({"event": manifest["event"], "git_commit": manifest["git_commit"],
                      "files": len(manifest["files"]), "training": manifest["training"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
