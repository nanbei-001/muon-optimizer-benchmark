import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path(__file__).resolve().parent / "data"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def prepare():
    DATA.mkdir(exist_ok=True)
    path = DATA / "tinyshakespeare.txt"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Tiny Shakespeare SHA-256 mismatch")
    if not path.exists():
        with NamedTemporaryFile(dir=DATA, delete=False) as stream:
            stream.write(raw)
            temporary = Path(stream.name)
        temporary.replace(path)
    text = raw.decode("utf-8")
    vocabulary = sorted(set(text))
    splits = dict(train=(0, 9 * len(text) // 10), tune=(9 * len(text) // 10, 19 * len(text) // 20),
                  validation=(19 * len(text) // 20, len(text)))
    metadata = dict(source=URL, sha256=SHA256, vocabulary=vocabulary, splits=splits)
    (DATA / "shakespeare.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return text, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["shakespeare"], required=True)
    parser.parse_args()
    text, metadata = prepare()
    print(f"Tiny Shakespeare: {len(text):,} characters, {len(metadata['vocabulary'])} tokens")
