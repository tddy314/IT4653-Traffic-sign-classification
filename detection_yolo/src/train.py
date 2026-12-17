"""Chạy một thí nghiệm. Mặc định ghi runs/ ở local, sao lưu sang thư mục riêng."""

import argparse
import platform
import re
import shutil
from pathlib import Path

import albumentations as A
import torch
import torchvision
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from .checkpoint import DriveSync, restore
from .utils import DATA, ROOT, sha, write_json


def arguments(config):
    args = dict(config)
    model = args.pop("model")
    args["augmentations"] = [
        A.RandomBrightnessContrast(
            brightness_limit=args.pop("brightness_limit"),
            contrast_limit=args.pop("contrast_limit"),
            p=args.pop("contrast_probability"),
        )
    ]
    get_cfg(overrides=args)  # kiểm tra tên và kiểu theo chính phiên bản đã cài
    if not args["save"] or not args["val"] or not args["pretrained"]:
        raise ValueError("Cần save, val và pretrained")
    return model, args


def train(
    config,
    name,
    dataset=DATA,
    backup=ROOT / "backups",
    resume=False,
    runs=ROOT / "runs",
    model=None,
    after_save=None,
):
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("RUN_NAME chỉ dùng chữ, số, _ và -")
    local, remote = Path(runs).resolve() / name, Path(backup).resolve() / name
    data = Path(dataset).resolve() / "data.yaml"
    if not data.is_file() or local == remote:
        raise ValueError("Kiểm tra data.yaml hoặc thư mục backup")
    weights, args = arguments(config)
    spec = {
        "config": config,
        "ultralytics": ultralytics.__version__,
        "data_yaml": sha(data),
    }
    for path in (data.parent / "metadata").glob("*.json"):
        spec[path.name] = sha(path)
    manifest = remote / "experiment.json"
    if resume:
        if not manifest.exists():
            raise FileNotFoundError(f"Thiếu {manifest}, từ chối chạy mới")
        previous = yaml.safe_load(manifest.read_text())
        # Chỉ cho giảm batch khi thiếu VRAM, không thay lịch học, ảnh hoặc split.
        old_batch = previous["config"].pop("batch")
        current = dict(spec, config=dict(config))
        batch = current["config"].pop("batch")
        if current != previous or not 0 < batch <= old_batch:
            raise ValueError("Cấu hình hoặc dữ liệu khác run đã lưu")
        start, best_epoch = restore(remote, local, data)
        model = YOLO(str(local / "weights/last.pt"))
    else:
        if local.exists() or remote.exists():
            raise FileExistsError(f"{name} đã tồn tại. Resume hoặc đổi tên.")
        start, best_epoch = 0, 0
        model = model or YOLO(weights)
        write_json(manifest, spec)
        write_json(
            remote / "environment.json",
            {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "torchvision": str(torchvision.__version__),
                "ultralytics": ultralytics.__version__,
                "cuda": torch.version.cuda,
                "albumentations": A.__version__,
                "device": torch.cuda.get_device_name(0)
                if torch.cuda.is_available() and config["device"] != "cpu"
                else "cpu",
                "pretrained_sha256": sha(weights) if Path(weights).is_file() else None,
            },
        )
    sync = DriveSync(local, remote, start, best_epoch)
    model.add_callback("on_train_start", sync.on_start)
    model.add_callback("on_model_save", sync.on_save)
    model.add_callback("on_train_end", sync.on_end)
    if after_save:
        model.add_callback("on_model_save", after_save)
    model.train(
        data=str(data),
        project=str(local.parent),
        name=name,
        exist_ok=True,
        resume=resume,
        **args,
    )
    return local / "weights/best.pt"


def smoke(config, dataset=DATA, work=ROOT / "runs/smoke", check_resume=False):
    """Chép 8+4 ảnh sang thư mục tạm, độc lập cả trọng số và log."""
    import tempfile

    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)
        for split, n in (("train", 8), ("val", 4)):
            for kind in ("images", "labels"):
                (folder / kind / split).mkdir(parents=True)
            for p in sorted((dataset / "images" / split).glob("*.png"))[:n]:
                shutil.copyfile(p, folder / "images" / split / p.name)
                shutil.copyfile(
                    dataset / "labels" / split / (p.stem + ".txt"),
                    folder / "labels" / split / (p.stem + ".txt"),
                )
        (folder / "data.yaml").write_text(
            "train: images/train\nval: images/val\nnames: [traffic_sign]\n"
        )
        params = dict(
            config,
            epochs=1,
            batch=2,
            imgsz=320,
            workers=0,
            close_mosaic=0,
            plots=False,
            save_period=-1,
        )

        def run(**kwargs):
            return train(
                params,
                "smoke",
                folder,
                folder / "backup",
                runs=folder / "runs",
                **kwargs,
            )

        if check_resume:
            # Mô phỏng runtime reset với thư mục SSD trống sau epoch 1.
            class Disconnect(Exception):
                pass

            def disconnect(_trainer):
                raise Disconnect

            params.update(epochs=2)
            try:
                run(after_save=disconnect)
            except Disconnect:
                (folder / "runs").rename(folder / "interrupted")
            else:
                raise RuntimeError("Callback không chạy")
            run(resume=True)
            history = (folder / "runs/smoke/results.csv").read_text().splitlines()
            if [int(x.split(",")[0]) for x in history[1:]] != [1, 2]:
                raise RuntimeError("Resume sai lịch sử")
        else:
            run()
        print("Smoke test OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/train.yaml")
    p.add_argument("--name", default="yolo11s_960")
    p.add_argument("--backup", type=Path, default=ROOT / "backups")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check-resume", action="store_true")
    p.add_argument("--device")
    cli = p.parse_args()
    cfg = yaml.safe_load(cli.config.read_text())
    if cli.device:
        cfg["device"] = cli.device
    if cli.smoke or cli.check_resume:
        smoke(cfg, check_resume=cli.check_resume)
    else:
        train(cfg, cli.name, backup=cli.backup, resume=cli.resume)
