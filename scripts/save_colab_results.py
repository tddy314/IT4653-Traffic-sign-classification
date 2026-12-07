"""Save a ZIP exported in a Colab notebook output to this local project."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile


MIME = "application/vnd.gtsrb.results+json"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def save_export(notebook_path, output_dir):
    notebook = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    payload = None
    for cell in reversed(notebook.get("cells", [])):
        for output in reversed(cell.get("outputs", [])):
            candidate = output.get("data", {}).get(MIME)
            if candidate is not None:
                payload = json.loads(candidate) if isinstance(candidate, str) else candidate
                break
        if payload is not None:
            break
    if payload is None:
        raise ValueError("No export found. Run the 'VS Code: export ZIP' cell on Colab, then press Ctrl+S.")
    name = payload["filename"]
    if not isinstance(name, str) or "/" in name or "\\" in name or not name.endswith(".zip"):
        raise ValueError("Invalid export filename.")
    content = base64.b64decode(payload["base64"], validate=True)
    checksum = hashlib.sha256(content).hexdigest()
    if len(content) != payload["size_bytes"] or checksum != payload["sha256"]:
        raise ValueError("Incomplete export. Re-run the export cell and save the notebook again.")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        bad_file = archive.testzip()
        if bad_file is not None:
            raise ValueError(f"Invalid ZIP member: {bad_file}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / name
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() == checksum:
            return target
        raise FileExistsError(f"A different file already exists: {target}")
    with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".part", delete=False) as temporary:
        temporary.write(content)
        temporary_path = Path(temporary.name)
    temporary_path.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=PROJECT_ROOT / "notebooks/03_gtsrb_train_cnn_improved.ipynb")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/classification")
    args = parser.parse_args()
    try:
        target = save_export(args.notebook, args.output_dir)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Could not save results: {exc}\n")
    print(f"Saved results: {target}")


if __name__ == "__main__":
    main()
