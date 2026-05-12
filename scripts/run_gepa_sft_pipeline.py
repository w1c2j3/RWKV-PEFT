#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
GENERATOR_DIR = ROOT_DIR / "tools" / "gepa_sft_generator"
GENERATOR_MANIFEST = GENERATOR_DIR / "Cargo.toml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the in-repo GEPA generator and produce one strict RWKV SFT jsonl "
            "that can be passed directly to scripts/run_sft.sh."
        )
    )
    parser.add_argument(
        "--config",
        default=str(GENERATOR_DIR / "config.local.toml"),
        help="GEPA generator TOML config. Copy tools/gepa_sft_generator/config.example.toml first.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional generator sample limit.")
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Reuse existing GEPA done outputs and only export/combine/normalize.",
    )
    parser.add_argument(
        "--old-sft",
        action="append",
        default=[],
        help="Existing strict or near-strict SFT json/jsonl to merge. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "data" / "sft_pipeline"),
        help="Directory for exported and final SFT jsonl files.",
    )
    parser.add_argument("--name", default="gepa_combined", help="Output dataset name prefix.")
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="Also export failed answer rows from GEPA. Normally leave this off.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print commands before running them.",
    )
    return parser.parse_args()


def run(cmd: list[str], debug: bool) -> None:
    if debug:
        print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def resolve_config_path(config_path: Path, configured_path: str | None, default: str) -> Path:
    raw_path = Path(configured_path or default)
    if raw_path.is_absolute():
        return raw_path
    return config_path.parent / raw_path


def read_output_jsonl_path(config_path: Path) -> str | None:
    current_section = ""
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line.strip("[]").strip()
            continue
        if current_section != "output" or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() != "jsonl_path":
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            return value[1:-1]
        return value
    return None


def gepa_done_paths(config_path: Path) -> tuple[Path, Path]:
    jsonl_path = resolve_config_path(
        config_path,
        read_output_jsonl_path(config_path),
        "data/rwkv_train.jsonl",
    )
    base_dir = jsonl_path.parent
    dataset_name = jsonl_path.stem
    dataset_dir = base_dir / dataset_name
    return dataset_dir / "done" / "success.jsonl", dataset_dir / "done" / "failed.jsonl"


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        raise SystemExit(
            f"missing config: {config_path}\n"
            f"copy {GENERATOR_DIR / 'config.example.toml'} to {GENERATOR_DIR / 'config.local.toml'} "
            "and fill in dataset/model/env settings"
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_generate:
        cmd = [
            "cargo",
            "run",
            "--manifest-path",
            str(GENERATOR_MANIFEST),
            "--release",
            "--",
            "synthesize",
            "--config",
            str(config_path),
        ]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        run(cmd, args.debug)

    success_path, failed_path = gepa_done_paths(config_path)
    if not success_path.exists():
        raise SystemExit(f"missing GEPA success output: {success_path}")

    generated_sft = output_dir / f"{args.name}.generated.raw_sft.jsonl"
    generated_text = output_dir / f"{args.name}.generated.raw_sft.text_only.jsonl"
    export_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts" / "export_gepa_sft.py"),
        "--success-path",
        str(success_path),
        "--output-path",
        str(generated_sft),
        "--text-only-output-path",
        str(generated_text),
    ]
    if failed_path.exists():
        export_cmd.extend(["--failed-path", str(failed_path)])
    if args.include_failed:
        export_cmd.append("--include-failed")
    run(export_cmd, args.debug)

    strict_sft = output_dir / f"{args.name}.strict_sft.jsonl"
    strict_text = output_dir / f"{args.name}.strict_sft.text_only.jsonl"
    summary_path = output_dir / f"{args.name}.strict_sft.summary.json"
    normalize_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts" / "normalize_sft_detection_format.py"),
        "--input-path",
        str(generated_sft),
    ]
    for old_sft in args.old_sft:
        normalize_cmd.extend(["--input-path", str(Path(old_sft).expanduser().resolve())])
    normalize_cmd.extend(
        [
            "--output-path",
            str(strict_sft),
            "--text-only-output-path",
            str(strict_text),
            "--summary-path",
            str(summary_path),
        ]
    )
    run(normalize_cmd, args.debug)

    result = {
        "generated_sft": str(generated_sft),
        "strict_sft": str(strict_sft),
        "strict_text": str(strict_text),
        "summary": str(summary_path),
        "train_command": f"MODEL_PATH=/path/to/rwkv.pth SFT_JSONL={strict_sft} bash scripts/run_sft.sh",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
