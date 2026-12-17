"""Fetch or validate the legacy llama2.c Stories260K assets. Python 3.10+."""
import argparse
import hashlib
from pathlib import Path
import struct
import urllib.request

REV = "0bd21da7698eaf29a0d7de3992de8a46ef624add"
HASHES = {
    "stories260K.bin": "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
    "tok512.bin": "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312",
}


def check_hash(name, data):
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"{name} SHA256 mismatch against revision {REV}")


BASE = f"https://huggingface.co/karpathy/tinyllamas/resolve/{REV}/stories260K/"
DEST = Path(__file__).resolve().parents[1] / "public" / "models" / "stories260K"


def check_weights(data):
    if len(data) < 28:
        raise ValueError("truncated model header")
    dim, hidden, layers, heads, kv, vocab, ctx = struct.unpack_from("<7i", data)
    if (dim, layers, heads, kv, abs(vocab), ctx) != (64, 5, 8, 4, 512, 512) or not 1 <= hidden <= 1024:
        raise ValueError("unexpected Stories260K dimensions or file format")
    head_dim = dim // heads
    kv_dim = kv * head_dim
    per_block = 2*dim + 2*dim*dim + 2*dim*kv_dim + 3*hidden*dim
    count = dim*abs(vocab) + layers*per_block + dim + ctx*head_dim
    if vocab < 0:
        count += dim*abs(vocab)
    if len(data) != 28 + 4*count:
        raise ValueError("unexpected model length")


def check_tokenizer(data):
    if len(data) < 4:
        raise ValueError("truncated tokenizer header")
    limit, = struct.unpack_from("<I", data)
    if not 1 <= limit <= 4096:
        raise ValueError("invalid maximum token size")
    cursor = 4
    for _ in range(512):
        if cursor + 8 > len(data):
            raise ValueError("missing tokenizer entry")
        size, = struct.unpack_from("<I", data, cursor + 4)
        cursor += 8 + size
        if size > limit or cursor > len(data):
            raise ValueError("invalid token size")
    if cursor != len(data):
        raise ValueError("unexpected tokenizer data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download missing assets")
    args = parser.parse_args()
    for name, validate in [("stories260K.bin", check_weights), ("tok512.bin", check_tokenizer)]:
        path = DEST / name
        if not path.exists() and args.fetch:
            with urllib.request.urlopen(BASE + name, timeout=30) as response:
                data = response.read(2_000_001)
            check_hash(name, data)
            validate(data)
            DEST.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(data)
        data = path.read_bytes()
        check_hash(name, data)
        validate(data)
        print(name, len(data), "SHA256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
