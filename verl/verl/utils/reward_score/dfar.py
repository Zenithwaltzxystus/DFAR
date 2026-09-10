"""
DFAR reward scoring functions for vidoseek, mmlongdoc, and other RAG datasets.

修改点：
- 格式得分逻辑改为：必须"每一步 assistant 输出整体就是一个合法 JSON（除空白外无其他文本）"
  且该 JSON 满足 action/fields/arguments 等约束，才得 1 分；否则 0 分。
"""

import re
import json


# ----------------------------
# JSON 解析与抽取工具函数
# ----------------------------

def get_answer_from_predict_str(text):
    """Extract answer from JSON format.
    Expected format:
    {"think": "...", "action": "answer", "arguments": {}, "answer": "..."}
    """
    return extract_answer_from_json(text)


def extract_answer_from_json(text):
    """Extract answer from JSON format response.
    Expected format:
    {"think": "...", "action": "answer", "arguments": {}, "answer": "the answer"}
    """
    try:
        json_objects = extract_all_json_objects(text)

        # 从后往前找最后一个 action="answer" 的 JSON
        for json_obj in reversed(json_objects):
            if json_obj.get("action") == "answer" and "answer" in json_obj:
                answer = json_obj.get("answer")
                if answer is not None:
                    return str(answer)
        return None
    except Exception:
        return None


def extract_all_json_objects(text):
    """Extract all valid JSON objects from text."""
    json_objects = []
    i = 0
    while i < len(text):
        if text[i] == "{":
            brace_count = 0
            end_idx = -1
            for j in range(i, len(text)):
                if text[j] == "{":
                    brace_count += 1
                elif text[j] == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = j
                        break

            if end_idx != -1:
                json_str = text[i : end_idx + 1]
                try:
                    parsed = json.loads(json_str)
                    if isinstance(parsed, dict):
                        json_objects.append(parsed)
                except json.JSONDecodeError:
                    pass
                i = end_idx + 1
            else:
                i += 1
        else:
            i += 1
    return json_objects


def remove_text_between_tags(text):
    """Remove text between <|im_start|> and <|im_end|> tags (user blocks)."""
    pattern = r"<\|im_start\|>user.*?<\|im_end\|>"
    return re.sub(pattern, "", text)


def calculate_anls(gold_labels, prediction, threshold=0.7):
    """Calculate Average Normalized Levenshtein Similarity (ANLS)."""
    try:
        from Levenshtein import distance as levenshtein_distance
    except ImportError:
        return 1.0 if prediction in gold_labels else 0.0

    max_scores = []
    for gold_label in gold_labels:
        ld = levenshtein_distance(prediction, gold_label)
        max_len = max(len(prediction), len(gold_label))
        nld = 0.0 if max_len == 0 else (ld / max_len)
        score = (1 - nld) if nld < threshold else 0.0
        max_scores.append(score)
    return max(max_scores) if max_scores else 0.0


# ----------------------------
# 严格格式校验（每步必须整体为合法 JSON）
# ----------------------------

VALID_ACTIONS = {"search", "crop", "ocr", "answer"}
REQUIRED_FIELDS = {"think", "action", "arguments", "answer"}


def _is_valid_region(region):
    """Validate a normalized non-empty box [x1, y1, x2, y2]."""
    if not isinstance(region, (list, tuple)) or len(region) != 4:
        return False
    for value in region:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
    x1, y1, x2, y2 = (float(value) for value in region)
    return 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0


def is_valid_step_json(obj):
    """
    判定一个 step 的 JSON 是否“合法”：
    1) 必须是 dict，且包含 think/action/arguments/answer 四个字段
    2) action 必须在 VALID_ACTIONS 内
    3) arguments 必须是 dict
    4) 针对不同 action 做更严格校验：
       - search: arguments.query 为非空 str，answer 必须为 None
       - crop/ocr: arguments.image_id 为非空 str，arguments.region 为合法 region，answer 必须为 None
       - answer: arguments 为 dict（可空），answer 不能为 None（建议为 str/number/bool 等可转 str）
    """
    if not isinstance(obj, dict):
        return False

    if not REQUIRED_FIELDS.issubset(obj.keys()):
        return False

    action = obj.get("action")
    if action not in VALID_ACTIONS:
        return False

    # 类型校验
    if not isinstance(obj.get("think"), str):
        return False
    if not isinstance(obj.get("arguments"), dict):
        return False

    args = obj["arguments"]
    ans = obj.get("answer", None)

    if action == "search":
        q = args.get("query", "")
        if not isinstance(q, str) or not q.strip():
            return False
        if ans is not None:
            return False
        return True

    if action in ("crop", "ocr"):
        image_id = args.get("image_id", "")
        region = args.get("region", None)
        if not isinstance(image_id, str) or not image_id.strip():
            return False
        if not _is_valid_region(region):
            return False
        if ans is not None:
            return False
        return True

    if action == "answer":
        # arguments 已经保证是 dict
        if ans is None:
            return False
        return True

    return False


def parse_step_as_single_json(step_text):
    """
    严格解析：step_text（去掉首尾空白）必须整体就是一个 JSON object（不能夹杂其它文字）。
    返回 parsed dict 或 None。
    """
    s = step_text.strip()
    if not s:
        return None
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


# ----------------------------
# Reward 计算
# ----------------------------

def compute_format_reward_only(predict_str: str, ground_truth: str = None, extra_info=None) -> float:
    """
    （保留原函数，若你还会单独用它）
    这里不改语义：仍然是 “至少一次 tool call + 最终 answer” 才给 1。
    """
    predict_str = remove_text_between_tags(predict_str)
    json_objects = extract_all_json_objects(predict_str)

    has_tool_call = False
    has_answer = False

    for json_obj in json_objects:
        action = json_obj.get("action", "")
        if all(key in json_obj for key in ["think", "action", "arguments", "answer"]):
            if action in ("search", "crop", "ocr"):
                has_tool_call = True
            elif action == "answer" and json_obj.get("answer") is not None:
                has_answer = True

    return 1.0 if (has_tool_call and has_answer) else 0.0


def compute_per_step_format_reward(predict_str: str) -> float:
    """
    新逻辑（你要求的）：
    - 先按轨迹拆成每个 assistant step
    - 每一步：输出内容（除空白外）必须整体是一个 JSON object
      且该 JSON 满足 is_valid_step_json
    - 全部步骤都满足 -> 1.0，否则 -> 0.0
    """
    # 抽取所有 assistant 响应
    pattern = r"<\|im_start\|>assistant\n(.*?)(?=<\|im_end\|>|$)"
    steps = re.findall(pattern, predict_str, re.DOTALL)

    if not steps:
        return 0.0

    for step_text in steps:
        parsed = parse_step_as_single_json(step_text)
        if parsed is None:
            return 0.0
        if not is_valid_step_json(parsed):
            return 0.0

    return 1.0


def compute_score(predict_str: str, ground_truth: str, extra_info=None) -> float:
    """
    DFAR datasets 的格式分：
    - 必须每一步都严格输出合法 JSON（且整步仅包含 JSON）
    - 全部满足得 1，否则得 0
    """
    return compute_per_step_format_reward(predict_str)
