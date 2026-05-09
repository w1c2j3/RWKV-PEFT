#!/usr/bin/env python3
import argparse
import json
import re
import sys
from pathlib import Path


ANSWER_RE = re.compile(r"[A-J]")
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

FORMAT_SELF_CHECK_TRIGGERS = (
    "输出规则",
    "规则要求",
    "规则说",
    "规则1",
    "规则10",
    "最后只输出",
    "只输出单个选项字母",
    "最终输出",
    "最终答案",
    "Return the answer",
    "native format",
    "concise reasoning",
    "bad style",
    "The answer is",
    "I should",
    "I will",
    "我应该",
    "为了遵守",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize MCQ SFT rows to: User: <question>\\n\\n"
            "Assistant: <think><clean reasoning></think><answer>."
        )
    )
    parser.add_argument("--input-path", required=True, help="Input structured jsonl.")
    parser.add_argument("--output-path", required=True, help="Output structured jsonl.")
    parser.add_argument(
        "--text-only-output-path",
        default="",
        help='Optional jsonl output with only {"text": "..."} rows.',
    )
    parser.add_argument("--summary-path", default="", help="Optional summary json path.")
    return parser.parse_args()


def normalize_newlines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    return text.strip()


def normalize_user(text: str) -> str:
    text = normalize_newlines(text)
    lines = [line.rstrip() for line in text.splitlines()]
    collapsed: list[str] = []
    blank = False
    for line in lines:
        if not line.strip():
            if not blank:
                collapsed.append("")
            blank = True
            continue
        collapsed.append(line)
        blank = False
    return "\n".join(collapsed).strip()


def extract_answer(row: dict, assistant: str) -> str:
    answer = str(row.get("expected_answer", "") or "").strip().upper()
    if ANSWER_RE.fullmatch(answer):
        return answer

    outside_think = THINK_RE.sub("", assistant).strip()
    matches = ANSWER_RE.findall(outside_think[-200:])
    if matches:
        return matches[-1]
    matches = ANSWER_RE.findall(assistant[-200:])
    if matches:
        return matches[-1]
    raise ValueError("missing final answer letter")


def extract_reasoning(assistant: str) -> str:
    assistant = normalize_newlines(assistant)
    match = THINK_RE.search(assistant)
    if match:
        return match.group(1).strip()
    raise ValueError("missing <think> block")


def strip_format_self_check(reasoning: str) -> str:
    reasoning = normalize_newlines(reasoning)
    paragraphs = re.split(r"\n\s*\n", reasoning)
    if not paragraphs:
        return reasoning

    cut_index = None
    tail_start = max(0, int(len(paragraphs) * 0.55))
    for index in range(tail_start, len(paragraphs)):
        paragraph = paragraphs[index]
        if any(trigger in paragraph for trigger in FORMAT_SELF_CHECK_TRIGGERS):
            cut_index = index
            break

    if cut_index is not None:
        paragraphs = paragraphs[:cut_index]

    cleaned = "\n\n".join(paragraph.strip() for paragraph in paragraphs if paragraph.strip())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned or reasoning


def format_assistant(reasoning: str, answer: str) -> str:
    reasoning = strip_format_self_check(reasoning)
    return f"<think>\n{reasoning}\n</think>{answer}"


def normalize_row(row: dict) -> dict:
    user = row.get("user")
    assistant = row.get("assistant")
    if not isinstance(user, str) or not user.strip():
        raise ValueError("missing user")
    if not isinstance(assistant, str) or not assistant.strip():
        raise ValueError("missing assistant")

    user = normalize_user(user)
    assistant = normalize_newlines(assistant)
    answer = extract_answer(row, assistant)
    reasoning = extract_reasoning(assistant)
    formatted_assistant = format_assistant(reasoning, answer)

    copied = dict(row)
    copied["user"] = user
    copied["assistant"] = formatted_assistant
    copied["expected_answer"] = answer
    copied["text"] = f"User: {user}\n\nAssistant: {formatted_assistant}"
    copied["sft_detection_format"] = True
    return copied


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input_path)
    rows: list[dict] = []

    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
                rows.append(normalize_row(row))
            except Exception as exc:
                raise SystemExit(f"line {line_no}: {exc}") from exc

    output_path = Path(args.output_path)
    write_jsonl(output_path, rows)

    if args.text_only_output_path:
        write_jsonl(Path(args.text_only_output_path), [{"text": row["text"]} for row in rows])

    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "text_only_output_path": args.text_only_output_path,
        "written_rows": len(rows),
    }
    if args.summary_path:
        summary_path = Path(args.summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
