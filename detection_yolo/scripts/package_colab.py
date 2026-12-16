"""Đóng gói theo danh sách cho phép, kiểm tra CRC từng thành viên."""

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import DATA, sha
from src.validate import validate


def write_archive(base, files, dest):
    tmp = dest.with_suffix(".part")
    with ZipFile(tmp, "w") as z:
        for path in sorted(files):
            method = ZIP_STORED if path.suffix == ".png" else ZIP_DEFLATED
            z.write(path, path.relative_to(base), compress_type=method)
    with ZipFile(tmp) as z:
        bad = z.testzip()
        if bad or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError(f"ZIP lỗi: {bad}")
        print(
            dest.name,
            len(z.namelist()),
            "files",
            round(tmp.stat().st_size / 1e6, 2),
            "MB",
        )
    tmp.replace(dest)


def main():
    validate()
    dest = ROOT / "dist"
    dest.mkdir(exist_ok=True)
    files = [
        ROOT / "requirements.txt",
        ROOT / "README.md",
        ROOT / "src/scene_crc32.txt",
        ROOT / "notebooks/train_colab.ipynb",
    ]
    for sub, pattern in (
        ("src", "*.py"),
        ("configs", "*.yaml"),
        ("scripts", "*.py"),
        ("tests", "*.py"),
    ):
        files.extend((ROOT / sub).glob(pattern))
    write_archive(ROOT, files, dest / "project.zip")
    dataset = [
        DATA / "data.yaml",
        DATA / "metadata/scenes.json",
        DATA / "metadata/audit.json",
    ]
    for pattern in ("images/*/*.png", "labels/*/*.txt", "splits/*.txt"):
        dataset.extend(DATA.glob(pattern))
    write_archive(DATA, dataset, dest / "dataset.zip")
    (dest / "SHA256SUMS").write_text(
        "".join(f"{sha(dest / f)}  {f}\n" for f in ("project.zip", "dataset.zip"))
    )


if __name__ == "__main__":
    main()
