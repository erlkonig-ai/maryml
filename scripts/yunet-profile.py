#!/usr/bin/env python3
"""Read Nsight SQLite timestamps, not model tensors or a CPU reference.

nsys export --type sqlite --output trace.sqlite trace.nsys-rep
python3 scripts/yunet-profile.py trace.sqlite
"""
import json
import math
import sqlite3
import statistics
import sys

with sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True) as db:
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    ranges = [
        (start, end)
        for start, end, text, text_id in db.execute(
            "SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL"
        )
        if (text or names.get(text_id)) == "yunet_device_frame"
    ]
    ranges.sort()
    if len(ranges) < 100:
        raise SystemExit(f"Expected at least 100 warm frame ranges, found {len(ranges)}")
    kernels = list(db.execute(
        "SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ))
    milliseconds, counts, streams = [], [], set()
    for start, end in ranges:
        frame = [(a, b, stream) for a, b, stream in kernels if a < end and b > start]
        if not frame or any(a < start or b > end for a, b, _ in frame):
            raise SystemExit("Missing kernels or a kernel crosses a synchronized frame boundary")
        milliseconds.append(sum(b - a for a, b, _ in frame) / 1e6)
        counts.append(len(frame))
        streams.update(stream for _, _, stream in frame)
    milliseconds.sort()
    print(json.dumps({
        "frames": len(ranges),
        "kernel_sum_ms": {
            "median": statistics.median(milliseconds),
            "p95": milliseconds[math.ceil(0.95 * len(milliseconds)) - 1],
        },
        "kernel_count_min": min(counts),
        "kernel_count_max": max(counts),
        "streams": sorted(streams),
        "scope": "sum of CUDA kernel activity durations inside each warm NVTX frame; excludes copies, dispatch, sync, JPEG and NMS",
    }, indent=2))
