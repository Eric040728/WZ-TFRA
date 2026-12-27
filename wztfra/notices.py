"""Evidence selection and single-clause parsing for the study notice format."""

import json
import re
import urllib.request
from datetime import datetime, timedelta

import numpy as np

prompts = {
    "site": "主线首阶段施工桩号范围",
    "closure": "主线首阶段封闭方向和范围",
    "east_lanes": "东向开放几条或获分配几条车道",
    "west_lanes": "西向开放几条或获分配几条车道",
    "contraflow": "是否借用对向半幅或明确使用同幅其他车道",
    "timing": "主线首阶段实际启用与结束时间，尚未发布请选择0",
}


def select_site(source, prospective=True):
    """Optional local Qwen inference. Return an exact clause or an empty string."""

    sentences = [""] + [p.strip() for p in re.split(r"[。\n]+", source) if p.strip()]
    choices = list(range(len(sentences)))
    candidates = {key: choices for key in prompts}
    schema = {
        "type": "object",
        "properties": {k: {"enum": candidates[k]} for k in prompts},
        "required": list(prompts),
        "additionalProperties": False,
    }
    guide = "你负责定位证据，输出每项最相关的句子编号。只选主线首个阶段，避开收费站、绕行和下阶段。字段没有明确的证据时返回0。"
    if prospective:
        guide += "\n主线明确维持通行时，也要抽取主线桩号、开放车道数和适用时段。主线不封闭并不意味着没有主线安排。排除匝道、收费站或第二阶段的描述。"
    guide += "\n" + "\n".join(
        f"{key}：{meaning}，只从编号{candidates[key]}中选。"
        for key, meaning in prompts.items()
    )
    if prospective:
        guide += "\n主线明确维持通行时，也要抽取主线桩号、开放车道数和适用时段。主线不封闭并不意味着没有主线安排。排除匝道、收费站或第二阶段的描述。"
    guide += "\n" + "\n".join(f"{i} {s}" for i, s in enumerate(sentences) if i)
    payload = {
        "model": "qwen3-vl-4b",
        "messages": [{"role": "user", "content": guide}],
        "temperature": 0,
        "max_tokens": 150,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "line_refs", "schema": schema},
        },
    }
    req = urllib.request.Request(
        "http://127.0.0.1:18087" + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = json.load(resp)
    picked = json.loads(raw["choices"][0]["message"]["content"])
    if any(type(picked.get(k)) is not int or picked[k] not in choices for k in prompts):
        raise ValueError("Invalid evidence index")
    source_spans = {key: sentences[picked[key]] for key in prompts}

    return source_spans["site"]


def parse_site(source, span):
    """Extract all fields from the same clause, without stitching multiple phases."""
    if span not in source:
        raise ValueError("Unsupported source span")
    values = {}
    for field, direction in [("east_lanes", "东向"), ("west_lanes", "西向")]:
        match = re.search(direction + r"[^，。]*?([一二两三])条", span)
        values[field] = (
            {"一": 1, "二": 2, "两": 2, "三": 3}[match[1]] if match else None
        )
    timing = re.search(r"(\d{4})年(\d+)月(\d+)日(\d\d:\d\d)至(\d\d:\d\d)", span)
    values["effective_start"] = values["effective_end"] = None
    if timing:
        year, month, day, start, end = timing.groups()
        date = f"{year}-{int(month):02}-{int(day):02}"
        values.update(effective_start=f"{date} {start}", effective_end=f"{date} {end}")
    speed = re.search(r"(\d+)\s*km/h", span)
    values["work_speed_kmh"] = int(speed[1]) if speed else None
    values["direction"] = "E" if "东向中间及外侧车道封闭" in span else None

    return values


def schedule(fields, published, issue, direction):
    """Return six bin signs using the right endpoint of each 5-minute bin."""
    if published > issue:
        raise ValueError("Notice was not available at issue time")
    if direction not in ("E", "W"):
        raise ValueError("Expected E or W")
    signs = np.zeros(6, dtype=int)
    if direction == "W" or not (
        fields.get("effective_start") and fields.get("effective_end")
    ):
        return signs
    start = datetime.fromisoformat(fields["effective_start"])
    stop = datetime.fromisoformat(fields["effective_end"])
    lanes = fields.get("east_lanes")
    closed = (
        lanes == 1
        and fields.get("direction") == "E"
        and fields.get("work_speed_kmh") == 20
    )
    for i in range(6):
        end = issue + timedelta(minutes=5 * (i + 1))
        if start < end <= stop:
            signs[i] = int(lanes == 3) - int(closed)
    return signs
