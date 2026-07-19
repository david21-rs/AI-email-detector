import re
import pandas as pd
from config import SEED


def parse_bodies(path):
    """Split a formatted email file into a list of raw email bodies."""
    raw = open(path, encoding="utf-8").read()
    parts = re.split(r'\n\s*\d+\.\s+\S+@\S+:\s*', raw)
    return [p.strip() for p in parts if p.strip()]


def parse_meta(path):
    """Return (number, address, body) tuples — used for the email browser."""
    raw     = open(path, encoding="utf-8").read()
    pat     = re.compile(r'(?m)^(\d+)\.\s+(\S+@\S+):\s*')
    matches = list(pat.finditer(raw))
    out = []
    for i, m in enumerate(matches):
        body = raw[m.end(): matches[i+1].start() if i+1 < len(matches) else len(raw)]
        out.append((m.group(1), m.group(2), body.strip()))
    return out


def clean(t):
    """Lowercase, strip URLs, remove special chars, collapse whitespace."""
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r"[^a-zA-Z0-9\s.,!?']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_ds(human_path, ai_path):
    """Load and shuffle both email files into a single labelled DataFrame."""
    hb = parse_bodies(human_path)
    ab = parse_bodies(ai_path)
    df = pd.DataFrame({"text": hb + ab, "label": [0] * len(hb) + [1] * len(ab)})
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df["clean"] = df["text"].apply(clean)
    return df, len(hb), len(ab)