"""Merge the study and live data files into the single-file dashboard."""
import json
import pathlib

DASH = pathlib.Path(__file__).resolve().parents[1] / "dashboard"


def write(name: str, obj: dict) -> None:
    (DASH / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")))


def render() -> pathlib.Path:
    data = {k: json.loads((DASH / f"{k}.json").read_text()) if (DASH / f"{k}.json").exists() else None
            for k in ("study", "live")}
    out = DASH / "index.html"
    out.write_text((DASH / "template.html").read_text().replace(
        "/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    return out
