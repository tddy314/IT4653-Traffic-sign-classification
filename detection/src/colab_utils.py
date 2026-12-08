"""Google Colab & Google Drive dataset, storage, and environment utilities."""

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional

from tqdm.auto import tqdm

from src.config import GTSDB_TRAIN_ZIP_URL, DetectorConfig, is_colab_env


def mount_google_drive(mount_point: str = "/content/drive") -> Optional[Path]:
    """Mount Google Drive inside a Colab notebook kernel (or return existing MyDrive path)."""
    my_drive = Path(mount_point) / "MyDrive"
    if my_drive.is_dir():
        print(f"[Colab] Google Drive đã được kết nối tại: {my_drive}")
        return my_drive

    if "google.colab" not in sys.modules:
        print(
            "[Colab] Không chạy trực tiếp trong kernel notebook Colab (hoặc chưa mount Drive). "
            "Nếu dùng lệnh CLI `!python`, hãy mount Drive ở một ô notebook trước."
        )
        return None

    from google.colab import drive  # type: ignore

    drive.mount(mount_point, force_remount=False)
    if my_drive.is_dir():
        print(f"[Colab] Đã mount Google Drive thành công: {my_drive}")
        return my_drive
    return None


def is_gtsdb_ready(raw_data_dir: Path) -> bool:
    """Return True if `gt.txt` and all 600 GTSDB `.ppm` scene images exist in `raw_data_dir`."""
    if not raw_data_dir.is_dir():
        return False
    gt_file = raw_data_dir / "gt.txt"
    if not gt_file.is_file():
        return False
    return len(list(raw_data_dir.glob("*.ppm"))) >= 600


def download_file_with_progress(url: str, dst_path: Path) -> Path:
    """Download a file via HTTP(S) with a `tqdm` progress bar and atomic `.part` rename."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (GTSDB-Colab-Loader)"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total_bytes = int(resp.headers.get("Content-Length", 0))
        with (
            open(tmp_path, "wb") as out_f,
            tqdm(
                total=total_bytes if total_bytes > 0 else None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {dst_path.name}",
            ) as pbar,
        ):
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                pbar.update(len(chunk))

    tmp_path.replace(dst_path)
    return dst_path


def extract_gtsdb_zip(zip_path: Path, target_dir: Path) -> Path:
    """Extract `TrainIJCNN2013.zip` into `target_dir` so `gt.txt` and `*.ppm` sit at `target_dir/`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Data] Đang giải nén {zip_path} -> {target_dir} ...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        for member in tqdm(members, desc="Extracting GTSDB", leave=False):
            rel_parts = Path(member.filename).parts
            # Strip top-level `TrainIJCNN2013/` wrapper folder if present in archive
            if len(rel_parts) > 1 and rel_parts[0] == "TrainIJCNN2013":
                rel_path = Path(*rel_parts[1:])
            else:
                rel_path = Path(*rel_parts)

            out_path = target_dir / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, open(out_path, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)

    if not is_gtsdb_ready(target_dir):
        raise RuntimeError(
            f"Giải nén hoàn tất nhưng không tìm thấy đủ 600 ảnh .ppm và gt.txt trong {target_dir}"
        )
    print(f"[Data] Dữ liệu GTSDB đã sẵn sàng tại: {target_dir}")
    return target_dir


def ensure_gtsdb_data(
    raw_data_dir: Path,
    extra_zip_paths: Optional[Iterable[Path]] = None,
    auto_download: bool = True,
    url: str = GTSDB_TRAIN_ZIP_URL,
    cache_zip_to: Optional[Path] = None,
) -> Path:
    """Ensure GTSDB (`00000.ppm..00599.ppm` + `gt.txt`) exists at `raw_data_dir`.

    Search order:
    1. Already extracted at `raw_data_dir` (or nested `raw_data_dir / 'TrainIJCNN2013'`).
    2. Pre-existing `TrainIJCNN2013.zip` in `extra_zip_paths`, project folders, `/content`, or Google Drive.
    3. Automatic download from `GTSDB_TRAIN_ZIP_URL` when `auto_download=True`.
    """
    raw_data_dir = Path(raw_data_dir)
    if is_gtsdb_ready(raw_data_dir):
        print(f"[Data] Đã tìm thấy bộ dữ liệu GTSDB tại: {raw_data_dir}")
        return raw_data_dir

    nested_dir = raw_data_dir / "TrainIJCNN2013"
    if is_gtsdb_ready(nested_dir):
        print(f"[Data] Đã tìm thấy dữ liệu GTSDB tại thư mục con: {nested_dir}")
        return nested_dir

    candidate_zips: List[Path] = []
    if extra_zip_paths:
        candidate_zips.extend(Path(p) for p in extra_zip_paths)
    if cache_zip_to:
        candidate_zips.append(Path(cache_zip_to))

    candidate_zips.extend(
        [
            raw_data_dir.parent / "TrainIJCNN2013.zip",
            raw_data_dir.parent.parent / "TrainIJCNN2013.zip",
            Path("/content/TrainIJCNN2013.zip"),
            Path("/content/drive/MyDrive/TrainIJCNN2013.zip"),
            Path("/content/drive/MyDrive/IT4653_Traffic_Sign_Detection/TrainIJCNN2013.zip"),
            Path("/content/drive/MyDrive/IT4653-Traffic-sign-classification/TrainIJCNN2013.zip"),
        ]
    )

    seen = set()
    for zp in candidate_zips:
        zp_str = str(zp)
        if zp_str in seen:
            continue
        seen.add(zp_str)
        if zp.is_file() and zipfile.is_zipfile(zp):
            print(f"[Data] Tìm thấy file nén có sẵn: {zp}")
            return extract_gtsdb_zip(zp, raw_data_dir)

    if not auto_download:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu GTSDB tại {raw_data_dir} và không có sẵn TrainIJCNN2013.zip. "
            "Hãy bật `--auto-download` hoặc đặt `TrainIJCNN2013.zip` vào Google Drive / thư mục dự án."
        )

    download_target = (
        Path("/content/TrainIJCNN2013.zip")
        if is_colab_env()
        else (raw_data_dir.parent / "TrainIJCNN2013.zip")
    )
    print(f"[Data] Chưa có GTSDB. Đang tải TrainIJCNN2013.zip (~1.05 GiB) từ nguồn học thuật...")
    download_file_with_progress(url, download_target)

    if cache_zip_to is not None:
        cache_zip_to = Path(cache_zip_to)
        if not cache_zip_to.exists() and cache_zip_to.parent.exists():
            print(f"[Data] Đang sao lưu TrainIJCNN2013.zip sang Google Drive ({cache_zip_to})...")
            shutil.copy2(download_target, cache_zip_to)

    return extract_gtsdb_zip(download_target, raw_data_dir)


def build_colab_config(
    persist_dir: Optional[Path] = None,
    fast_work_dir: Path = Path("/content/gtsdb_workspace"),
    **overrides,
) -> DetectorConfig:
    """Create a `DetectorConfig` optimized for Google Colab.

    - Keeps raw `.ppm` images & processed JSON manifests on Colab's fast local SSD (`fast_work_dir`)
      to avoid slow Google Drive FUSE I/O during DataLoader batching.
    - Stores `checkpoints/` and `outputs/` in `persist_dir` (e.g., on Google Drive) when provided
      so trained weights and plots survive Colab session disconnects.
    """
    fast_work_dir = Path(fast_work_dir)
    save_root = Path(persist_dir) if persist_dir is not None else fast_work_dir

    params = {
        "project_root": fast_work_dir,
        "raw_data_dir": fast_work_dir / "data_gtsdb",
        "processed_dir": fast_work_dir / "data" / "processed",
        "checkpoint_dir": save_root / "checkpoints",
        "output_dir": save_root / "outputs",
    }
    params.update(overrides)
    return DetectorConfig(**params)
