#!/usr/bin/env python3
"""Filter SlideVQA training examples using twelve candidate judgments."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_source(path: Path):
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    examples = payload.get("examples") if isinstance(payload, dict) else payload
    if not isinstance(examples, list):
        raise ValueError("Source must be a JSON list or an object with an 'examples' list.")
    return payload, examples


def load_judgments(path: Path):
    by_uid = defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            uid = item.get("uid", item.get("id"))
            candidate_id = item.get("candidate_id")
            if uid is None or candidate_id is None or "correct" not in item:
                raise ValueError(
                    f"Line {line_number} must contain 'uid', 'candidate_id', and boolean 'correct'."
                )
            if not isinstance(item["correct"], bool):
                raise ValueError(f"Line {line_number}: 'correct' must be true or false.")
            candidate_key = str(candidate_id)
            if candidate_key in by_uid[str(uid)]:
                raise ValueError(f"Line {line_number}: duplicate candidate_id {candidate_id} for UID {uid}.")
            by_uid[str(uid)][candidate_key] = item["correct"]
    return by_uid


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Remove a SlideVQA training example only when all twelve stochastic "
            "candidate completions are judged correct. Candidate judgments use "
            "JSONL records: {\"uid\": \"...\", \"candidate_id\": 0, \"correct\": true}."
        )
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate_judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates_per_example", type=int, default=12)
    args = parser.parse_args()

    payload, examples = load_source(args.source)
    judgments = load_judgments(args.candidate_judgments)
    source_uids = [str(example["uid"]) for example in examples]
    if len(source_uids) != len(set(source_uids)):
        raise ValueError("Source example UIDs must be unique.")

    expected = args.candidates_per_example
    unknown = sorted(set(judgments) - set(source_uids))
    if unknown:
        raise ValueError(f"Judgments contain {len(unknown)} unknown UIDs; first: {unknown[0]}")
    for uid in source_uids:
        count = len(judgments.get(uid, []))
        if count != expected:
            raise ValueError(f"UID {uid} has {count} judgments; expected exactly {expected}.")

    retained = [
        example
        for example in examples
        if not all(judgments[str(example["uid"])].values())
    ]
    output_payload = dict(payload) if isinstance(payload, dict) else {}
    output_payload["examples"] = retained
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(output_payload, stream, ensure_ascii=False, indent=2)

    removed = len(examples) - len(retained)
    print(f"Input: {len(examples)}")
    print(f"Removed (12/12 correct): {removed}")
    print(f"Retained: {len(retained)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
