import json
from datasets import Dataset
import os
import datasets
import argparse
from tqdm import tqdm

USER_PROMPT = """
## CRITICAL OUTPUT RULE (STRICT)
- Output MUST be exactly ONE JSON object and NOTHING else.
- Output MUST start with "{" and end with "}".
- Do NOT output any natural language outside the JSON (no explanations, no tags, no markdown).
- The JSON must contain exactly the keys: think, action, arguments, answer.
- Only one JSON object can be output at one step.

## PLACEHOLDER BAN (STRICT)
- NEVER output placeholder strings such as:
  "...", "the query string", "your query", "your answer", "<...>", "TBD", "N/A".
- If you are about to output any placeholder-like text, instead generate a real, specific content.

Question (IMPORTANT - This is what you need to answer)
{question}

## Role
You are a question-answering agent for long-document understanding with vision. You may directly understand image content when it is clearly readable. When precision is required or you are uncertain, use tools (search, crop, ocr).

## Thinking / Planning Principles
- Keep an internal plan, but ONLY expose a brief high-level plan in the JSON field "think" (1-3 sentences). No long chain-of-thought.
- Do NOT guess if a tool can reduce uncertainty.
- Prefer minimal tool use: answer directly if evidence is clearly readable and unambiguous.

### (1) Evidence-first Rule (anti-loop, MUST follow)
- The input message may already contain evidence images identified by explicit image_id strings (e.g., "image_01", "image_04"). These images should be treated as the primary source of information. 
- If evidence images are provided, you should prioritize verifying and analyzing them first before attempting any external search. You should use crop then optionally ocr, OR (C) ocr (extract exact text).
- After processing the evidence images:
   - If the information obtained is sufficient to answer the question, provide the final answer.
   - If the evidence images do not contain enough information, you may then call the search tool to retrieve additional images.
- When calling the search tool, rewrite the query based on: the original question, and the information already extracted from the evidence images. For example,search: {"query": "Your rewritten query."}.

### (2) CROP or OCR usage rule (adaptive, precision-aware)
- You MAY answer directly from the image WITHOUT CROP or OCR if the required info is clearly visible and unambiguous.
- You SHOULD use CROP or OCR when:
  - The question needs exact characters: dates/times/numbers/IDs/session numbers/quotes/precise names or titles,
  - AND you are not fully certain by direct reading (small text, dense layout, multi-column, blur, scan).
- OCR is NOT limited to tables/charts/formulas; it can be used for normal headings and paragraphs too.
- For date questions: if not 100% sure about the exact date range, use OCR.

### (3) Region / Coordinate System Rule
- region = [x1, y1, x2, y2], normalized floats in [0,1]
  - (0,0) top-left; x rightward; y downward
  - 0 <= x1 < x2 <= 1, 0 <= y1 < y2 <= 1
- Default zoom regions (crop to zoom, then OCR if needed):
  - Header/title: [0, 0, 1, 0.25]
  - Main body:    [0, 0.2, 1, 0.8]
  - Footer/notes: [0, 0.8, 1, 1]
  - Two-column split:
    - Left:  [0, 0.2, 0.5, 0.85]
    - Right: [0.5, 0.2, 1, 0.85]
- Full-page OCR (if needed): [0, 0, 1, 1]

## Tools (available actions)
- search: {"query": "<string>"}
- crop:  {"image_id": "<image_id>", "region": [x1, y1, x2, y2]}
- ocr:   {"image_id": "<image_id>", "region": [x1, y1, x2, y2]}

## When to Use search (with quality requirements)
- Use search when:
  1) You already processed the latest evidence images and still cannot find the answer.
- The search query MUST be specific and relevant to the question.
  - It MUST NOT be generic placeholder text.
  - It SHOULD include key entities from the question (e.g., "28th", "UNESCO", "Paris", "IOC") and disambiguate acronyms if needed.

## When to Stop
- Answer only when you have the exact requested info.
- If uncertain after reasonable attempts, provide the best supported answer and state what is missing.

## STRICT JSON OUTPUT SHAPE
{
  "think": "brief plan (1-3 sentences)",
  "action": "search" | "crop" | "ocr" | "answer",
  "arguments": {},
  "answer": "string" | null
}

Rules:
- If action != "answer": answer MUST be null.
- If action == "answer": arguments MUST be {}.
- If action == "search": arguments MUST be {"query": "<a real specific query>"}.
- If action == "crop"/"ocr": arguments MUST include image_id that actually appeared in the latest user message.
"""

# all_examples = [example for example in all_examples if example['query'] not in sft_questions]
def convert_dataset(USER_PROMPT, file_list, file_source_list, output_name):
    all_examples = []
    for file_name, source_type in zip(file_list, file_source_list):
        with open(file_name, "r") as f:
            file_data = json.load(f)
            data_list = file_data["examples"]
            for item in data_list:
                item['source'] = source_type
            all_examples.extend(data_list)

    def normalize_reason_type(value):
        v = str(value or '').strip().lower().replace('-', '_').replace(' ', '_')
        if v in {'singlehop', 'single_hop'}:
            return 'single_hop'
        if v in {'multihop', 'multi_hop'}:
            return 'multi_hop'
        return 'Nan'

    def normalize_mmlongbench_source_type(value):
        # 统一到评测指标使用的 5 类
        mapping = {
            'pure-text (plain-text)': 'Text',
            'plain-text': 'Text',
            'text': 'Text',
            'table': 'Table',
            'chart': 'Chart',
            'figure': 'Figure',
            'generalized-text (layout)': 'Layout',
            'layout': 'Layout',
        }

        if isinstance(value, list):
            norm_list = []
            for x in value:
                key = str(x or '').strip().lower()
                norm_list.append(mapping.get(key, str(x)))
            return '####'.join(norm_list) if norm_list else 'Nan'

        key = str(value or '').strip().lower()
        return mapping.get(key, str(value) if value else 'Nan')

    for example in all_examples:
        source = str(example.get('source', '')).lower()
        meta_info = example.get('meta_info', {}) or {}

        if 'vidoseek' in source:
            example['reason_type'] = normalize_reason_type(meta_info.get('query_type', ''))
            content_type = str(meta_info.get('source_type', '') or '').strip()
            example['content_type'] = content_type if content_type else 'Nan'

        elif 'slidevqa' in source or 'slide_1' in source:
            query_type = str(meta_info.get('query_type', '') or '')
            ql = query_type.lower().replace('-', '_').replace(' ', '_')
            example['reason_type'] = normalize_reason_type(ql)

            if 'non_span' in ql or 'nonspan' in ql:
                example['content_type'] = 'NonSpan'
            elif 'single_span' in ql or 'singlespan' in ql:
                example['content_type'] = 'SingleSpan'
            elif 'multi_span' in ql or 'multispan' in ql:
                example['content_type'] = 'MultiSpan'
            else:
                example['content_type'] = 'Nan'

        elif 'mmlongdoc' in source or 'mmlongbench' in source:
            st = meta_info.get('source_type', [])
            example['content_type'] = normalize_mmlongbench_source_type(st)
            example['reason_type'] = str(meta_info.get('doc_type', '') or 'Nan')

        else:
            example['content_type'] = 'Nan'
            example['reason_type'] = 'Nan'

    dataset = Dataset.from_dict({
        "id": [str(example["uid"]) for example in all_examples],
        "problem": [example["query"] for example in all_examples],
        "prompt": [USER_PROMPT.replace('{question}',example["query"]) for example in all_examples],
        "answer": [example["reference_answer"] for example in all_examples],
        "file_name": [example["meta_info"]["file_name"] for example in all_examples],
        "reference_page": [example["meta_info"]["reference_page"] for example in all_examples],
        "data_source_type": [example["source"] for example in all_examples],
        "query_content_type": [example["content_type"] for example in all_examples],
        "query_reason_type": [example["reason_type"] for example in all_examples]
    })

    def make_map_fn_test(split):
        def process_fn(example, idx):
            prompt = example.pop('prompt')
            answer = example.pop('answer')
            problem = example.pop('problem')
            data_source = example.pop('data_source_type')
            reference_page = example.pop('reference_page')
            file_name = example.pop('file_name')
            # images = example.pop('images')
            query_content_type = example.pop('query_content_type')
            query_reason_type = example.pop('query_reason_type')

            data = {
                "data_source": data_source,
                "prompt": [{
                    "role": "user",
                    "content": prompt,
                }],
                # "images": images,
                "ability": "math",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": answer
                },
                "extra_info": {
                    'split': split,
                    'index': idx,
                    'answer': answer,
                    "question": problem,
                    "content_type": query_content_type,
                    "reason_type": query_reason_type,
                    "file_name": file_name,
                    "reference_page": reference_page
                }
            }
            return data
        return process_fn

    test_dataset = dataset.map(function=make_map_fn_test('test'), with_indices=True, num_proc=8)

    output_path = str(output_name)
    if not output_path.endswith('.parquet'):
        output_path = f'./data/{output_path}.parquet'
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    test_dataset.to_parquet(output_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Convert a unified DFAR JSON file to Parquet.")
    parser.add_argument("--input", default="./data/slidevqa_refined.json")
    parser.add_argument("--source", default="slidevqa")
    parser.add_argument("--output", default="slidevqa")
    args = parser.parse_args()
    convert_dataset(
        USER_PROMPT,
        [args.input],
        [args.source],
        args.output,
    )
