import json
from utils.paths import Paths


def save_stats(stats: dict, paths: Paths, step):
    file = paths.tts_checkpoints/"stats.txt"
    with open(file, "a", encoding="utf-8") as f:
        f.write(json.dumps(stats)+"\n")


def stats_str(stats: dict):
    v = ""
    for key, value in stats.items():
        if value < 0:
            continue
        v += f"{key}:{'%.4f'%value} "
    return v
