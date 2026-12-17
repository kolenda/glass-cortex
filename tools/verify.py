"""Check the real model against the committed baseline. Run from repo root."""
import json
import math
from pathlib import Path
import subprocess
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(actual, expected):
    require(len(actual) == len(expected) == 2, "expected two prompts")
    for item, ref in zip(actual, expected):
        for field in ("prompt", "ids"):
            require(item[field] == ref[field], field)
        for key in ("logits", "last_layer_attention"):
            rows = [item[key]] if key == "logits" else item[key]
            refs = [ref[key]] if key == "logits" else ref[key]
            width = 512 if key == "logits" else len(ref["ids"])
            require(len(rows) == len(refs) == (1 if key == "logits" else 8), key)
            for i, (row, baseline) in enumerate(zip(rows, refs)):
                require(len(row) == len(baseline) == width, key)
                for j, (v, target) in enumerate(zip(row, baseline)):
                    require(math.isfinite(v) and abs(v-target) <= 1e-4 + 1e-4*abs(target),
                            f"{key}[{i},{j}] {v} vs {target}")
                if key == "last_layer_attention":
                    require(min(row) >= 0 and abs(sum(row)-1) <= 1e-5, "invalid probabilities")
        top = max(range(512), key=item["logits"].__getitem__)
        require(top == max(range(512), key=ref["logits"].__getitem__), "argmax")
        print(item["prompt"], "top-1 ID", top)
    print("PASS 2 prompts, 1024 logits, 16 attention rows")


if __name__ == "__main__":
    subprocess.run([sys.executable, "tools/model.py"], check=True)
    data = subprocess.check_output([str(Path(sys.argv[1]).resolve())])
    verify(json.loads(data), json.loads(Path("tests/golden.json").read_bytes()))
