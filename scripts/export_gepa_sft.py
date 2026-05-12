#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


ANSWER_LABEL_RE = re.compile(r"([A-J])\s*\.?\s*$")
BLANK_LINE_RE = re.compile(r"\n[ \t]*\n+")
THINK_BLOCK_RE = re.compile(
    r"<think(?:ing)?>\s*(.*?)\s*</think(?:ing)?>",
    re.IGNORECASE | re.DOTALL,
)
THINK_CLOSE_RE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)
TRAILING_LABEL_RE = re.compile(r"\n?\s*[A-J]\s*$")
FORMAT_SELF_CHECK_MARKERS = (
    "Additional output rules",
    "Return the answer",
    "Final answer",
    "final answer must",
    "single uppercase option letter",
    "Bad style examples",
    "provider's native",
    "输出规则",
    "规则要求",
    "最终输出",
    "最后只输出",
    "只输出单个选项字母",
    "以单个选项字母结束",
    "不要添加额外解释",
    "不要输出",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export strict RWKV SFT jsonl from GEPA success / failed outputs."
    )
    parser.add_argument("--success-path", required=True, help="GEPA done/success.jsonl.")
    parser.add_argument("--failed-path", default="", help="Optional GEPA done/failed.jsonl.")
    parser.add_argument("--output-path", required=True, help="Structured SFT jsonl output.")
    parser.add_argument(
        "--text-only-output-path",
        default="",
        help='Optional text-only jsonl output. Each row is {"text": "..."}',
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="Also export failed answer rows. Normally keep this off.",
    )
    return parser.parse_args()


def normalize_text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def normalize_rwkv_content(text: str, role: str = "") -> str:
    text = normalize_text(text).replace("\r\n", "\n").replace("\r", "\n")
    text = BLANK_LINE_RE.sub("\n\n", text)
    if role:
        prefix = f"{role}:"
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
        if role == "User" and "\nAssistant:" in text:
            text = text.split("\nAssistant:", 1)[0].strip()
    return text.strip()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid jsonl line {line_no} in {path}: {exc}") from exc
    return rows


def extract_expected_answer(row: dict) -> str:
    raw = normalize_text(row.get("generated_item_json", ""))
    if not raw:
        return ""
    try:
        generated = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    return normalize_text(generated.get("answer", ""))


def canonical_answer_label(text: str) -> str:
    text = normalize_text(text)
    if len(text) == 1 and text.isalpha():
        return text.upper()
    match = ANSWER_LABEL_RE.search(text)
    return match.group(1).upper() if match else ""


def extract_assistant_final_label(assistant: str) -> str:
    assistant = normalize_text(assistant)
    split = THINK_CLOSE_RE.split(assistant, maxsplit=1)
    if len(split) == 2:
        label = canonical_answer_label(split[1])
        if label:
            return label
    return canonical_answer_label(assistant)


def strip_format_self_check(reasoning: str) -> str:
    lines = normalize_rwkv_content(reasoning).splitlines()
    cut = len(lines)
    for index, line in enumerate(lines):
        lower = line.lower()
        if any(marker.lower() in lower for marker in FORMAT_SELF_CHECK_MARKERS):
            cut = index
            break
    reasoning = "\n".join(lines[:cut]).strip()
    while True:
        stripped = TRAILING_LABEL_RE.sub("", reasoning).strip()
        if stripped == reasoning:
            return stripped
        reasoning = stripped


def extract_reasoning(assistant: str) -> str:
    match = THINK_BLOCK_RE.search(normalize_text(assistant))
    if not match:
        return ""
    return strip_format_self_check(match.group(1))


def build_assistant(row: dict) -> tuple[str, str]:
    assistant = normalize_text(row.get("assistant", ""))
    expected_answer = extract_expected_answer(row)
    expected_label = canonical_answer_label(expected_answer)
    if not expected_label:
        return "", expected_answer

    assistant_label = extract_assistant_final_label(assistant)
    if assistant_label != expected_label:
        return "", expected_label

    reasoning = extract_reasoning(assistant)
    if not reasoning:
        return "", expected_label
    return f"<think>\n{reasoning}\n</think>{assistant_label}", expected_label


def convert_rows(rows: list[dict], split: str) -> list[dict]:
    exported: list[dict] = []
    seen_task_ids: set[str] = set()

    for row in rows:
        task_id = normalize_text(row.get("task_id", ""))
        if task_id and task_id in seen_task_ids:
            continue
        if task_id:
            seen_task_ids.add(task_id)

        user = normalize_rwkv_content(row.get("user", ""), role="User")
        if not user:
            continue

        assistant, expected_answer = build_assistant(row)
        if not assistant:
            continue

        exported.append(
            {
                "task_id": task_id,
                "source_split": split,
                "source_status": normalize_text(row.get("status", "")),
                "answer_model": normalize_text(row.get("answer_model", "")),
                "expected_answer": expected_answer,
                "user": user,
                "assistant": assistant,
                "text": f"User: {user}\n\nAssistant: {assistant}",
            }
        )

    return exported


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    exported_rows = convert_rows(load_jsonl(Path(args.success_path)), "success")
    if args.include_failed and args.failed_path:
        exported_rows.extend(convert_rows(load_jsonl(Path(args.failed_path)), "failed"))

    write_jsonl(Path(args.output_path), exported_rows)
    if args.text_only_output_path:
        write_jsonl(Path(args.text_only_output_path), [{"text": row["text"]} for row in exported_rows])

    success_count = sum(1 for row in exported_rows if row["source_split"] == "success")
    failed_count = sum(1 for row in exported_rows if row["source_split"] == "failed")
    print(json.dumps({
        "success": success_count,
        "failed": failed_count,
        "total": len(exported_rows),
        "output_path": args.output_path,
        "text_only_output_path": args.text_only_output_path,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
