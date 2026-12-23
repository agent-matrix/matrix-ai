"""Build only reviewed public READMEs. Run offline from request handling."""
import json
import os
from pathlib import Path
import re

import httpx
from matrix_knowledge import Knowledge

MANIFEST = Path(__file__).with_name("sources.json")
PATH = Path(os.getenv("KB_PATH", "public.db"))


def sources():
    for repo, sha in json.loads(MANIFEST.read_text()).items():
        if not re.fullmatch(r"agent-matrix/[\w.-]+|ruslanmv/matrix-knowledge", repo):
            raise ValueError("Unapproved source owner")
        if not re.fullmatch("[a-f0-9]{40}", sha):
            raise ValueError("Expected immutable revision")
        yield repo, sha, f"https://github.com/{repo}/blob/{sha}/README.md"


def build(client, path=PATH):
    rows = []
    for repo, sha, link in sources():
        r = client.get(f"https://raw.githubusercontent.com/{repo}/{sha}/README.md")
        r.raise_for_status()
        if not r.text.strip() or len(r.content) > 262144 or b"\x00" in r.content:
            raise ValueError(f"Invalid document for {repo}")
        rows.append((repo, link, r.text))
    if not rows:
        raise ValueError("No sources")
    return Knowledge(path).build(rows)


if __name__ == "__main__":
    with httpx.Client(timeout=30, transport=httpx.HTTPTransport(retries=2)) as client:
        print(build(client))
