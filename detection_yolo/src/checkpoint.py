"""Đồng bộ một chiều từ SSD tới Drive. Chỉ mở .pt từ nguồn tin cậy."""

import csv
import os
import shutil
from pathlib import Path

import torch

from .utils import sha, write_json


def copy_checked(source, dest, backup=False):
    """Kiểm tra SHA trước khi thay đích. File tạm nằm cùng thư mục đích."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name("." + dest.name + ".part")
    shutil.copyfile(source, tmp)
    if sha(tmp) != sha(source):
        raise OSError(f"Copy lỗi: {dest}")
    if backup and dest.exists():
        copy_checked(dest, dest.with_name(dest.stem + ".backup.pt"))
    os.replace(tmp, dest)


def inspect_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path}. Không tự train từ đầu.")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or not (ckpt.get("ema") or ckpt.get("model")):
            raise ValueError("Thiếu model/ema")
        return ckpt
    except Exception as exc:
        raise ValueError(
            f"Checkpoint không đọc được: {path}. Kiểm tra bản backup."
        ) from exc


def resumable(ckpt, name):
    epoch = ckpt.get("epoch", -1)
    args = ckpt["train_args"]
    if epoch < 0 or not ckpt.get("optimizer") or epoch + 1 >= args["epochs"]:
        raise ValueError(
            "Checkpoint đã hoàn tất hoặc không có optimizer. Dùng best.pt để đánh giá."
        )
    if args["name"] != name or not ckpt["optimizer"].get("param_groups"):
        raise ValueError("Sai RUN_NAME hoặc thiếu param_groups")
    return epoch + 1


def restore(remote, local, data):
    if (remote / "completed.json").exists():
        raise ValueError("Run đã hoàn tất. Đánh giá best.pt hoặc đặt tên mới.")
    last = remote / "weights/last.pt"
    ckpt = inspect_checkpoint(last)
    start = resumable(ckpt, local.name)
    args = ckpt["train_args"]
    if (
        Path(args["project"]) / args["name"] != local
        or Path(args["data"]) != data
        or not args.get("exist_ok")
    ):
        raise ValueError(
            "Khôi phục đúng PROJECT_PATH, DATASET_PATH và RUN_NAME trước khi resume"
        )
    best = remote / "weights/best.pt"
    # Nếu mất kết nối sau khi commit last nhưng trước best, last chính là best mới.
    if ckpt["train_metrics"]["fitness"] == ckpt["best_fitness"]:
        best = last
    best_ckpt = inspect_checkpoint(best)
    if best_ckpt["best_fitness"] != ckpt["best_fitness"] or best_ckpt["epoch"] >= start:
        raise ValueError("best.pt và last.pt không cùng lịch sử. Kiểm tra backup.")
    copy_checked(last, local / "weights/last.pt")
    copy_checked(best, local / "weights/best.pt")
    if best == last:
        copy_checked(last, remote / "weights/best.pt")
    # results.csv có thể đang ghi khi máy mất kết nối. Dựng từ đúng epoch đã commit.
    history = ckpt["train_results"]
    if not history or len(history["epoch"]) != start:
        raise ValueError("Lịch sử epoch không hợp lệ")
    with (local / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(history.keys())
        writer.writerows(zip(*history.values(), strict=True))
    return start, best_ckpt["epoch"] + 1


class DriveSync:
    def __init__(self, local, remote, start=0, best_epoch=0):
        self.local, self.remote = local, remote
        self.start, self.best_epoch = start, best_epoch

    def on_start(self, trainer):
        if trainer.save_dir != self.local or trainer.start_epoch != self.start:
            raise RuntimeError("Sai run hoặc epoch. Dừng để tránh ghi đè.")
        if self.start:
            if not trainer.resume or trainer.scheduler.last_epoch != self.start - 1:
                raise RuntimeError("Scheduler chưa resume")
            trainer.stopper.best_epoch = self.best_epoch
            trainer.stopper.best_fitness = trainer.best_fitness
            print(
                f"Resume epoch {self.start + 1}, optimizer states={len(trainer.optimizer.state)}"
            )
        copy_checked(self.local / "args.yaml", self.remote / "args.yaml")

    def on_save(self, trainer):
        folder = self.remote / "weights"
        n = trainer.epoch + 1
        copy_checked(trainer.last, folder / "last.pt", backup=True)
        if trainer.fitness == trainer.best_fitness:
            copy_checked(trainer.best, folder / "best.pt", backup=True)
        copy_checked(trainer.csv, self.remote / "results.csv")
        # Ultralytics đánh số epoch từ 0. Drive lưu sau đúng 10, 20, ... epoch.
        if trainer.save_period > 0 and n % trainer.save_period == 0:
            copy_checked(trainer.last, folder / f"periodic_{n:04}.pt")
            for old in sorted(folder.glob("periodic_*.pt"))[:-2]:
                old.unlink()
        write_json(
            self.remote / "progress.json",
            {"epochs_completed": n, "fitness": float(trainer.fitness)},
        )

    def on_end(self, trainer):
        # final_eval đã strip optimizer. Không dùng hai file này để tiếp tục học.
        folder = self.remote / "weights"
        for model in (trainer.best, trainer.last):
            copy_checked(model, folder / model.name, backup=True)
        for ext in ("*.png", "*.jpg"):
            for plot in self.local.glob(ext):
                copy_checked(plot, self.remote / "plots" / plot.name)
        write_json(
            self.remote / "completed.json", {"epochs_completed": trainer.epoch + 1}
        )
