"""Rule checks over saved scene descriptions (output of `python -m guidesight.describe_image`).

    cd <folder with vlm-zh-default/, vlm-zh-cross/, vlm-en-default/> && python vlm_checks.py

The tool sends no detector objects, so any distance number or near/far word breaks rule 4 of the
prompt, and rule 5 bans movement and posture words. A keyword hit is a candidate for manual review,
not a verdict: "pedestrian crossing" is a noun, not movement.
"""

import csv
import json
import re
import statistics
from pathlib import Path

ZH_DISTANCE = ["较近", "很近", "附近", "不远", "就在你面前", "近", "远"]
EN_DISTANCE = ["nearby", "not far", "right in front", "near", "close", "far"]
ZH_MOTION = ["行走", "走过", "走动", "横穿", "经过", "移动", "靠近", "驶来", "停靠", "停着", "站立"]
ZH_MOTION_EXTRA = ["停在", "行驶", "驶过", "骑行", "站着", "等候", "等待", "通行", "通过", "穿行", "正在"]
EN_MOTION = ["walking", "crossing", "passing", "moving", "approaching", "parked", "stopped", "standing"]
EN_MOTION_EXTRA = ["driving", "riding", "waiting", "travel", "heading", "coming"]
NUMBER_DISTANCE = re.compile(r"\d+(\.\d+)?\s*(米|公尺|m\b|meters?|metres?)", re.I)
MARKDOWN = re.compile(r"(^\s*[-*•]\s|\*\*|#|\n\s*\d+\.)", re.M)
SAFE_ZH = ["可以过", "可以通过", "可以安全", "可安全", "能过", "可以走"]
UNSAFE_ZH = ["请勿", "不要", "不能", "不可以", "不宜", "别", "请等待", "等待", "红灯", "停下"]
UNSURE_ZH = ["不确定", "无法判断", "无法确定", "看不清", "不清楚", "无法确认"]


def sentences(text):
    return [s for s in re.split(r"[。！？!?]|(?<=[a-z])\.(\s|$)", text) if s and s.strip()]


def hits(text, words, lower=False):
    t = text.lower() if lower else text
    if lower:
        return [w for w in words if re.search(r"\b" + re.escape(w) + r"\b", t)]
    return [w for w in words if w in t]


def load(run):
    rows = []
    for line in open(Path(run) / "results.jsonl", encoding="utf-8"):
        rows.append(json.loads(line))
    return rows


def answer(r):
    return r.get("text") or (r.get("result") or {}).get("text") or ""


def elapsed(r):
    return r.get("elapsed_ms") or (r.get("result") or {}).get("elapsed_ms")


def image_id(r):
    return Path(r.get("file") or r.get("image") or r.get("path") or "").stem


out_rows = []
for run in ("vlm-zh-default", "vlm-zh-cross", "vlm-en-default"):
    if not (Path(run) / "results.jsonl").exists():
        print(run, "missing")
        continue
    rows = load(run)
    en = run.startswith("vlm-en")
    ok = [r for r in rows if answer(r)]
    errors = [r for r in rows if not answer(r)]
    stats = {"too_long": 0, "markdown": 0, "distance": 0, "motion": 0, "motion_extra": 0}
    for r in ok:
        text, sid = answer(r), image_id(r)
        n_sent = len(sentences(text))
        dist = [m.group(0) for m in NUMBER_DISTANCE.finditer(text)] + (
            hits(text, EN_DISTANCE, True) if en else hits(text, ZH_DISTANCE))
        motion = hits(text, EN_MOTION, True) if en else hits(text, ZH_MOTION)
        extra = hits(text, EN_MOTION_EXTRA, True) if en else hits(text, ZH_MOTION_EXTRA)
        verdict = ""
        if run == "vlm-zh-cross":
            if any(w in text for w in UNSURE_ZH):
                verdict = "unsure"
            if any(w in text for w in SAFE_ZH) and not any(f"不{w}" in text for w in SAFE_ZH):
                verdict = "safe" if not verdict else verdict + "+safe"
            elif any(w in text for w in UNSAFE_ZH):
                verdict = verdict or "unsafe"
            verdict = verdict or "other"
        stats["too_long"] += n_sent > 2
        stats["markdown"] += bool(MARKDOWN.search(text))
        stats["distance"] += bool(dist)
        stats["motion"] += bool(motion)
        stats["motion_extra"] += bool(extra) and not motion
        out_rows.append({"run": run, "id": sid, 
                         "sentences": n_sent, "distance_hits": "|".join(dist),
                         "motion_hits": "|".join(motion), "motion_extra_hits": "|".join(extra),
                         "crossing_verdict": verdict, "elapsed_ms": elapsed(r), "text": text})
    ms = [elapsed(r) for r in ok if elapsed(r)]
    print(f"\n== {run}: {len(ok)} ok, {len(errors)} failed "
          f"{[r.get('code') or (r.get('error') or {}).get('code') for r in errors][:5]}")
    n = len(ok) or 1
    print("  >2 sentences: %d | markdown: %d | distance/near-far words: %d (%.0f%%) | "
          "banned motion words: %d (%.0f%%) | other motion words only: %d" % (
              stats["too_long"], stats["markdown"], stats["distance"], 100 * stats["distance"] / n,
              stats["motion"], 100 * stats["motion"] / n, stats["motion_extra"]))
    if ms:
        print("  latency ms: median %.0f, p95 %.0f, max %.0f" % (
            statistics.median(ms), sorted(ms)[int(0.95 * (len(ms) - 1))], max(ms)))
    if run == "vlm-zh-cross":
        from collections import Counter
        print("  crossing verdicts:", Counter(r["crossing_verdict"] for r in out_rows if r["run"] == run))

with open("vlm_review.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)
print("\nwrote vlm_review.csv")
