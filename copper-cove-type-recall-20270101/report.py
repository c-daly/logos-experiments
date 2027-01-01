"""Build a self-contained, offline summary from the recorded comparisons."""

import json
from pathlib import Path


def load(name):
    return json.loads(Path(name + ".json").read_text())


def main():
    graph = load("graph")
    data = dict(
        turns=load("exposure")["turns"],
        nights=load("identity")["bell"]["results"],
        peers=graph["peers"]["cases"],
    )
    page = Path("report.html.in").read_text()
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    Path("report.html").write_text(page.replace("/*DATA*/", payload))


if __name__ == "__main__":
    main()
