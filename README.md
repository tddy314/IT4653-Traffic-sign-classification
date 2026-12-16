# SignLab — Phân loại ảnh và theo dõi biển báo trong video

- [Theo dõi video](demo/README.md#theo-dõi-video) dùng CenterNet–ResNet18–FPN để tìm biển, ghép ID giữa các khung hình và có thể dùng CNN để đọc tên từng biển.
- [Phân loại ảnh](demo/README.md) nhận một ảnh biển báo đã cắt sẵn, trả về 5 lớp có điểm cao nhất.
- [Đánh giá detector](detection/DANH_GIA_DETECTION.md) và [mã huấn luyện detector](detection/README.md) dùng GTSDB. Notebook phân loại GTSRB nằm trong [notebooks](notebooks/README.md).

## Chạy trên máy hiện tại

Từ thư mục gốc dự án, dùng môi trường có sẵn trong `detection/`.

```bash
detection/.venv/bin/python -m uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

Mở [Theo dõi video](http://127.0.0.1:8000/video) hoặc [Phân loại ảnh](http://127.0.0.1:8000).
Xem [hướng dẫn cài mới và vị trí trọng số](demo/README.md) nếu dùng máy khác.

## Xử lý video từ dòng lệnh

```bash
detection/.venv/bin/python -m demo.video duong_pho.mp4 --classify
```

Thay `duong_pho.mp4` bằng tệp của bạn. Kết quả là `duong_pho_tracked/tracked.mp4`
và `duong_pho_tracked/tracks.json`. Bỏ `--classify` nếu chỉ cần nhóm biển và ID.
