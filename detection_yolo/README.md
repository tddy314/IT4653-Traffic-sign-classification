# Phát hiện biển báo GTSDB bằng YOLO11s

Module độc lập trong `detection_yolo/`. Mỗi dự đoán có box, độ tin cậy và một lớp duy nhất `0 = traffic_sign`. Phạm vi dương là 43 loại biển GTSRB trong GTSDB. Detector không phân biệt 43 loại và chưa gắn CNN hoặc ByteTrack.

**Nếu đã có thư mục dist**, có thể đến ngay mục 4. Chạy mọi lệnh còn lại từ `detection_yolo/` để tránh nhầm package `src` của CenterNet.

## 1. Môi trường Arch Linux

Máy đã kiểm thử dùng Python 3.12, PyTorch 2.10 CPU và Ultralytics 8.4.40. Python cần từ 3.11 vì dùng `hashlib.file_digest`. Ví dụ với uv, không cần đổi driver.

```bash
cd detection_yolo
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cpu torch==2.10.0+cpu torchvision==0.25.0+cpu
uv pip install -r requirements.txt
uv pip check
```

Nếu dùng Python 3.12 có sẵn, tạo môi trường bằng `python3.12 -m venv .venv` và dùng `python -m pip` thay `uv pip` với `--index-url` thay `--index`. Colab giữ torch và torchvision CUDA của runtime. Các gói OpenCV thường được kéo theo bởi Ultralytics và Albumentations nên đặt cùng phiên bản.

## 2. Nguồn và tiền xử lý

Dữ liệu từ [kho GTSDB của Đại học Copenhagen](https://erda.ku.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html), DOI [10.17894/UCPH.358970EB-0474-4D8F-90B5-3F124D9F9BC6](https://doi.org/10.17894/UCPH.358970EB-0474-4D8F-90B5-3F124D9F9BC6). Khi viết báo cáo, trích Houben và cộng sự, *Detection of Traffic Signs in Real-World Images: The German Traffic Sign Detection Benchmark*, IJCNN 2013.

Trên máy hiện tại, đã có 600 cảnh trong `data_gtsdb/`, `downloads/test.zip` là TestIJCNN2013 chính thức và `downloads/gt_full.txt` trích từ FullIJCNN2013. Chạy lại bằng lệnh sau.

```bash
python -m src.prepare_dataset
```

Nếu bắt đầu từ một clone sạch, chỉ cần ZIP Full chứa 900 cảnh và nhãn. Có thể truyền đường dẫn thư mục Full đã giải nén thay cho ZIP.

```bash
mkdir -p downloads
curl -fL --retry 3 -o downloads/FullIJCNN2013.zip https://erda.ku.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip
python -m src.prepare_dataset --full downloads/FullIJCNN2013.zip
```

- Mỗi lần chỉ dùng một phương án. Đọc trực tiếp các file `NNNNN.ppm` cấp gốc. 853 file crop trong các thư mục lớp của Train chỉ phục vụ đối chiếu tọa độ. Không đọc `ex.txt` làm nhãn.
- Trong bản tải khảo sát, `gt.txt` rời từ kho có 852 dòng trùng nhãn train sau chuẩn hóa xuống dòng. Không dùng làm nhãn test. File trong Full có 1.213 dòng. Chương trình xác minh phạm vi và SHA-256 đã chuẩn hóa, đối chiếu nhãn Train, kiểm tra CRC32 từng PPM theo mục lục ZIP Full trong `src/scene_crc32.txt`. ID 00000–00299 của Test khớp 00600–00899 của Full sau cộng 600. Các bản ảnh được mã hóa lại có thể bị từ chối do khác CRC.
- Cả 852 dòng train khớp từng pixel với crop chính thức khi đọc tọa độ gốc **bắt đầu từ 1 và tính cả hai biên**. Đổi sang box pixel bắt đầu từ 0, biên phải và dưới mở bằng `[left-1, top-1, right, bottom)`. Chuẩn hóa tâm và kích thước bằng chiều rộng 1360, chiều cao 800. Mỗi dòng là `0 cx cy w h` với 10 chữ số thập phân. Ảnh âm tính có TXT rỗng.
- Bỏ đúng một dòng lặp của 00340, ghi vào `dataset/metadata/audit.json`. Dừng nếu sai class, tọa độ, ảnh, checksum hoặc nhãn mâu thuẫn. Nếu thư mục đích có file lạ, kiểm tra rồi dùng `--output` khác. Không ghi vào dữ liệu gốc.
- Test **00613 và 00881 trùng toàn bộ pixel**, với một box lệch ngang 1 px. Bản Linux dùng hard link cho hai ID, giữ nhãn chính thức của từng ID. ZIP lưu cả hai tên để tương thích khi giải nén thông thường. Không có ảnh trùng xuyên split. Báo cáo test có thêm P/R/F1 và recall theo cỡ trên 299 cảnh duy nhất, giữ 00613 theo thứ tự ID. mAP chính thức dùng 300 ID.
- Extended GTSDB có 1.814 và 841 dòng lần lượt ở train và test, dùng hệ nhãn khác với mã 665 cho Unknown. Không dùng để train, chia tập, chọn ngưỡng hoặc thay thế GT. Chỉ dùng tùy chọn khi rà soát FP sau đánh giá.

### Phương pháp chia tập

Giữ nguyên 300 ID test. Với 600 ảnh đầu, thu nhỏ ảnh xám xuống 68×40, gom thành phần liên thông của các cặp có tương quan trên 0,94 và chênh lệch tuyệt đối trung bình không quá 12/255. Ba cặp ứng viên là 00122–00558, 00439–00440 và 00553–00581. Đây là heuristic, chưa có ID chuỗi để bảo đảm phát hiện mọi cảnh cùng video.

Seed 42, xét 5.000 cách lấy 60 ảnh theo nhóm. Giảm sai lệch so với 10% về số ảnh âm tính, số ảnh có biển nhỏ, tổng box và bốn nhóm gốc, với trọng số phụ cho 43 lớp. Lưu ID vào `dataset/splits/`. Thư mục `metadata/` có ID gốc từng box, tọa độ pixel, kích thước và SHA-256 pixel BGR. YAML dùng đường dẫn tương đối theo thư mục chứa file.

| Tập | Ảnh | Âm tính | Box | Nhỏ | Vừa | Lớn |
|---|---:|---:|---:|---:|---:|---:|
| Train | 540 | 85 | 764 | 269 | 465 | 30 |
| Validation | 60 | 9 | 87 | 23 | 59 | 5 |
| Test chính thức | 300 | 65 | 361 | 104 | 247 | 10 |
| Tổng theo ID | 900 | 159 | 1.212 | 396 | 771 | 45 |

Dùng diện tích box ở ảnh gốc. Nhỏ dưới 32² px, vừa từ 32² đến dưới 96² px, lớn từ 96² px. Train có 165 ảnh chứa biển nhỏ, validation có 18. Với 600 ảnh phát triển, biển hẹp nhất rộng 17 px, sau resize cạnh dài về 960 còn khoảng 12 px. Đây là lý do thử thêm 1280, cần đo cả độ chính xác lẫn tốc độ.

## 3. Kiểm tra nhãn và biểu đồ

```bash
python -m src.validate
python -m src.analyze_dataset
python -m src.visualize
python -m unittest discover -s tests -v
```

Đối chiếu pixel, giải mã ngược nhãn YOLO với sai số cho phép 0,00001 px. Mở `reports/train_preview.jpg`, `reports/val_preview.jpg` và 24 PNG trong `reports/samples/`. Box màu vàng được đọc lại từ TXT. `reports/statistics.json` có thống kê từng split và tổng, gồm 43 lớp, tỷ lệ diện tích tính theo %, số biển mỗi ảnh. `reports/distribution.png` chỉ vẽ train và validation.

Kiểm thử tích hợp CPU tùy chọn bên dưới dùng trọng số pretrained, tự tải nếu thiếu. Mỗi lệnh sử dụng thư mục tạm riêng, 8 ảnh train và 4 ảnh validation ở 320 px. Lệnh thứ hai ngắt sau epoch 1, tách thư mục local rồi resume tới epoch 2. Không lấy kết quả smoke làm số liệu thực nghiệm.

```bash
python -m src.train --smoke --device cpu
python -m src.train --check-resume --device cpu
```

## 4. Đóng gói và upload lên Google Drive

```bash
python scripts/package_colab.py
(cd dist && sha256sum -c SHA256SUMS)
```

Script xác thực dataset, ghi ZIP theo danh sách file cho phép và kiểm tra CRC. Upload `dist/project.zip`, `dist/dataset.zip` và `dist/SHA256SUMS` vào `MyDrive/TrafficSignDetection/`. Khi thay ZIP, thay cả checksum. Không đưa .venv, dữ liệu gốc, Extended, cache hay trọng số vào ZIP.

## 5. Mở Colab và huấn luyện

Mở [Colab](https://colab.research.google.com/), chọn **File → Upload notebook**, mở [train_colab.ipynb](notebooks/train_colab.ipynb). Chọn **Runtime → Change runtime type → GPU**. Kiểm tra ô cấu hình, chạy tuần tự và cho phép mount Drive. Dữ liệu được chép vào SSD /content, Drive giữ archive và run. Dùng một runtime ghi cho mỗi RUN_NAME.

| Biến | Lần đầu | Ý nghĩa |
|---|---|---|
| IMAGE_SIZE | 960 | Tự chọn train.yaml hoặc train_1280.yaml |
| BATCH_SIZE | 8 hoặc 4 | Hạ xuống 4, 2, 1 trước khi giảm kích thước |
| EPOCHS | 150 | Tổng epoch, patience 30 |
| RUN_SMOKE | False | Thử 1 epoch riêng trước run chính |
| RUN_TRAIN | True | False để đánh giá lại run đã hoàn tất |
| RESUME | False | True khi có last.pt đang học dở |
| RUN_TEST | False | Bật sau khi đã chốt thí nghiệm |

Chỉ chạy một cấu hình mỗi lần. Baseline transfer learning từ `yolo11s.pt`, optimizer auto, AMP, seed 42, deterministic, 2 workers. Xem [train.yaml](configs/train.yaml) và [train_1280.yaml](configs/train_1280.yaml). Train có jitter HSV, tương phản ±12% với xác suất 0,30, dịch tối đa 6%, scale ±20%, xoay ±4°, mosaic 0,35 tắt trong 15 epoch cuối. Tắt flip, mixup, cutmix, shear, perspective. Validation và test không augmentation. Chưa có kết luận cấu hình nào tốt hơn.

## 6. Checkpoint và resume

Trong `MyDrive/TrafficSignDetection/runs/<RUN_NAME>/` có `experiment.json`, `environment.json`, `args.yaml`, `results.csv`, `progress.json`, `weights/`, `plots/`, `metrics/` và `sample/` tùy tiến độ.

- Callback `on_model_save` đồng bộ last sau mỗi epoch, best khi fitness validation đạt tốt nhất, giữ bản cũ dưới tên `*.backup.pt`. Kiểm tra SHA-256 file tạm trước khi thay đích. Drive giữ hai mốc `periodic_*.pt` gần nhất, đếm từ 1. Google Drive là dịch vụ từ xa, khi ngắt giữa lần ghi có thể phải quay về epoch trước.
- Khi Colab mất kết nối, giữ nguyên ZIP, đường dẫn, RUN_NAME và tổng EPOCHS. Đặt `RUN_TRAIN=True`, `RESUME=True`, `RUN_TEST=False`, chạy lại từ đầu. Có thể giảm batch. Chương trình kiểm tra checkpoint, khớp cấu hình và lịch sử, dựng lại CSV và gọi `YOLO(last).train(resume=True, ...)`. Ultralytics nạp optimizer, AMP scaler, EMA và dựng lại scheduler theo epoch. Kiểm tra log có đúng epoch tiếp theo. Cảnh báo về augmentation tùy chỉnh có thể xuất hiện ở 8.4.40, mã truyền lại transform từ YAML.
- Không tự chạy mới nếu checkpoint hỏng. Sao lưu thư mục run trước khi phục hồi thủ công. Chọn `last.backup.pt` còn optimizer và đổi bản sao của nó thành `last.pt`. Nếu sai lịch sử best, phục hồi thêm `best.backup.pt` khớp fitness. Không có epoch nào được lưu thì dùng tên run mới. Chỉ nạp .pt đáng tin cậy.
- Kết thúc bình thường, Ultralytics loại optimizer khỏi last và best. `completed.json` đánh dấu run hoàn tất. Để đánh giá, dùng `RUN_TRAIN=False`, `RESUME=False`. Seed và deterministic giúp tái lập nhưng không đảm bảo cùng bit giữa các loại GPU hoặc sau ngắt phiên.

Tham khảo [training và resume](https://docs.ultralytics.com/modes/train/) và [callback Ultralytics](https://docs.ultralytics.com/usage/callbacks/).

## 7. Đánh giá và phân tích lỗi

Notebook dùng `best.pt` theo fitness validation. Để chạy local, tải thư mục run từ Drive về `runs/`, giữ `weights/best.pt` và `results.csv`. Thay tên và kích thước theo run.

```bash
RUN=runs/yolo11s_960_seed42
python -m src.evaluate --weights "$RUN/weights/best.pt" --imgsz 960 --device cpu
python -m src.review_fp "$RUN/metrics/val"
```

- Ultralytics tính mAP50 và mAP50–95 từ mức confidence sàn 0,001, NMS IoU 0,60. Đường PR và F1-confidence trong `metrics/val/ultralytics/`. Xem `training_history.png` cho train/val loss và mAP từng epoch.
- Dự đoán được ghép giảm dần theo confidence với GT chưa dùng có IoU cao nhất từ 0,50. Chọn F1 cao nhất trên validation trong các ngưỡng 0,001 và 0,01–0,99 bước 0,01, ưu tiên recall rồi giảm FP khi hòa. `threshold.json` lưu ngưỡng và SHA của model, metadata. P/R/F1, recall từng cỡ và `confusion_fixed.png` dùng cùng ngưỡng, có thể khác giá trị mặc định trên plot của thư viện.
- `metrics.json` ghi thời gian forward và latency bình quân của detect sau warmup, batch 1, gồm tiền xử lý và hậu xử lý, loại đọc/ghi tệp. FPS bằng 1000 chia latency ms, với mức sàn dùng khi quét. So sánh tốc độ trên cùng phần cứng.
- `matches.json` có GT, TP, FP, FN theo ảnh. Trong `examples/`, GT xanh lam, TP xanh lá, FP đỏ, FN cam. Kiểm tra FN nhỏ, box lặp, FP có IoU 0,10–0,50 và TP chưa sát có IoU dưới 0,75. Chỉ xuất ví dụ khi có trường hợp tương ứng.
- FP chưa chứng minh đó là biển ngoài 43 lớp. Điền `manual_label` trong `fp_candidates.csv` sau khi kiểm tra ảnh, ví dụ `outside_43`, `background`, `localization`, `duplicate`, `uncertain`. Chạy lại `src.review_fp` để tổng hợp. Nếu có thư mục Extended local, `review.json` gợi ý các FP trùng hình học với biển bổ sung. Không suy ra lớp GTSRB từ ID Extended. Sao lưu CSV đã rà soát trước khi chạy evaluate lần nữa.

**Chỉ sau khi chốt mô hình và cấu hình**, bật RUN_TEST trong notebook hoặc chạy lệnh sau. Cần threshold validation trùng model, ảnh và tham số. Không dùng kết quả này chọn lại cấu hình.

```bash
python -m src.evaluate --weights "$RUN/weights/best.pt" --imgsz 960 --device cpu --test
```

## 8. Tải trọng số và inference

Trên Drive tải `runs/<RUN_NAME>/weights/best.pt` về `detection_yolo/best.pt` và đọc conf trong `metrics/val/threshold.json`. Thay 0.25 trong ví dụ bằng ngưỡng đã chốt. Dùng `--device 0` với CUDA. Video xuất MP4 không âm thanh, FPS cố định và JSONL theo frame. Ảnh xuất PNG và JSON.

```bash
python -m src.detect dataset/images/val/00003.png --weights best.pt --conf 0.25 --imgsz 960 --device cpu --crop --output reports/one
python -m src.detect dataset/images/val --weights best.pt --crop --padding 0.1 --output reports/folder
python -m src.detect duong_pho.mp4 --weights best.pt --output reports/video
```

```python
import cv2
from src.detect import TrafficSignDetector

detector = TrafficSignDetector(weights="best.pt", conf_threshold=0.25, imgsz=960)
frame = cv2.imread("dataset/images/val/00003.png")
detections = detector.detect(frame)
patches = list(detector.crops(frame, detections, padding=0.1))
overlay = detector.draw(frame, detections)
```

Đầu vào NumPy BGR uint8. Mỗi phần tử là `{"bbox": [x1,y1,x2,y2], "confidence": float, "class_id": 0}` trên ảnh gốc. Crop từ frame gốc, padding theo tỷ lệ mỗi cạnh. Khi tích hợp sau này, class 0 chỉ có nghĩa là traffic_sign, khác class 0 trong detector bốn nhóm cũ.
