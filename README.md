# SignLab — Phát hiện, nhận dạng và theo dõi biển báo

Chạy từ thư mục gốc trên máy hiện tại với môi trường của YOLO.

```bash
detection_yolo/.venv/bin/python -m uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

- [Phát hiện ảnh](http://127.0.0.1:8000/detect) tìm các biển trong ảnh đường phố bằng YOLO11s. Có thể đọc tên từng biển bằng CNN và tải ảnh đã vẽ khung.
- [Theo dõi video](http://127.0.0.1:8000/video) dùng cùng detector, ghép ID giữa các khung hình và xuất MP4 cùng JSON.
- [Phân loại ảnh](http://127.0.0.1:8000/) nhận một ảnh biển báo đã cắt sẵn và trả về 5 lớp có điểm cao nhất.

Đặt checkpoint YOLO đã huấn luyện tại `detection_yolo/best.pt`. Git bỏ qua file trọng số này. Xem [cách cài đặt và cấu hình](demo/README.md) khi dùng máy mới.

## Xử lý video từ dòng lệnh

```bash
detection_yolo/.venv/bin/python -m demo.video duong_pho.mp4 --classify
```

Kết quả nằm trong `duong_pho_tracked/tracked.mp4` và `duong_pho_tracked/tracks.json`. Bỏ `--classify` để chỉ xem vị trí, điểm phát hiện và ID. Có thể chọn lại detector cũ bằng `--detector centernet`.

## Tài liệu mô hình

- [Huấn luyện YOLO11s một lớp trên GTSDB](detection_yolo/README.md)
- [Notebook phân loại GTSRB](notebooks/README.md)
- [Huấn luyện CenterNet](detection/README.md) và [báo cáo đánh giá bốn nhóm](detection/DANH_GIA_DETECTION.md)
