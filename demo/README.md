# SignLab — Phân loại ảnh và theo dõi biển báo

FE dùng HTML/CSS/JavaScript, BE dùng FastAPI và PyTorch. Một server phục vụ cả
giao diện và API. Demo chạy **local**, không cần Colab hoặc GPU.

## Chạy demo

Từ thư mục gốc trên Windows, dùng PowerShell.

```powershell
.\.venv\Scripts\python.exe -m uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

Mở **http://127.0.0.1:8000**. Dừng server bằng Ctrl+C. API docs ở `/docs`.

Khi cài mới, tạo môi trường và cài thư viện trước khi khởi động server.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
```

Đặt ZIP `cnn_improved_20261207T062927488806Z.zip` trong
`outputs/classification/`. Backend đọc trực tiếp `best_model.pt` từ ZIP,
kiểm tra checksum của checkpoint đã chọn và nạp mô hình một lần lúc khởi động.
Biến môi trường `GTSRB_CHECKPOINT` có thể trỏ tới bản sao cùng checkpoint dạng
`.pt` hoặc ZIP ở vị trí khác. Không cần dataset để tải ảnh lên; các nút ảnh mẫu
chỉ hiện nếu có dữ liệu GTSRB local.

## Phân loại ảnh

1. Tải hoặc kéo thả ảnh JPG, PNG, WebP, BMP (tối đa 10 MB, 20 triệu pixel).
2. Nhấn **Phân loại ảnh**.
3. Xem tên biển báo tiếng Việt, ClassId, top 5 điểm softmax và thời gian suy luận.

Đầu vào là **một biển báo được chụp/cắt tương đối sát**. Ảnh được xoay theo EXIF
nếu có, chuyển RGB, resize bilinear 32×32 và chia 255. Không augmentation.
Mô hình ở eval mode, tắt Dropout và dùng thống kê BatchNorm đã học.

Ở chế độ phân loại ảnh, mô hình
luôn chọn trong 43 lớp GTSRB, kể cả ảnh ngoài phân phối; điểm softmax chưa
hiệu chỉnh và không phải xác suất đúng đã được kiểm chứng. Các tên tiếng Việt
diễn giải các lớp biển báo Đức trong dataset, không mở rộng tập lớp sang biển báo Việt Nam.
Ảnh upload được xử lý trong bộ nhớ, không lưu thành lịch sử trên server.

## Theo dõi video

Chạy server **một worker**. Trên Linux, môi trường của dự án đã có các thư viện cần thiết.

```bash
detection/.venv/bin/python -m uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

Để cài mới trên Linux, chạy `python -m venv .venv` rồi `.venv/bin/python -m pip install -r requirements-demo.txt` và dùng `.venv/bin/python` cho các lệnh bên dưới.

1. Mở [trang video](http://127.0.0.1:8000/video) và tải lên video MP4, MOV, M4V, WebM, MKV hoặc AVI.
2. Chọn **Đọc tên biển bằng CNN 43 lớp** để phân biệt biển cụ thể. Bỏ chọn để hiển thị bốn nhóm cấm, cảnh báo, hiệu lệnh và khác.
3. Nhấn **Bắt đầu theo dõi**. Có thể hủy khi đang xử lý. Khi hoàn tất, phát video hoặc tải MP4 và JSON. Tải kết quả trước khi tắt server.

Mỗi lần xử lý một video, tối đa 200 MiB và 3.600 khung hình trên web. Server giữ tạm 5 tác vụ gần nhất và xóa video đầu vào sau khi xử lý. Khi dừng server, thư mục tạm được dọn. Tác vụ và ID chỉ có hiệu lực trong phiên chạy này. Với video dài, dùng CLI bên dưới.

### Trọng số

Backend chỉ tải detector lần đầu có video. Thứ tự ưu tiên là `--checkpoint` (CLI), biến môi trường `GTSDB_CHECKPOINT`, sau đó hai tệp sau.

1. `detection/checkpoints/gtsdb_colab_results.zip` chứa `checkpoints/best_detector.pt` (epoch 38, 816 × 480).
2. `detection/checkpoints/best_detector.pt` (bản local đã kiểm tra là epoch 17, 680 × 400).

Các trọng số detection được bỏ qua trong Git. Nếu clone mới, cần sao chép ít nhất một trong hai tệp. Web còn cần trọng số GTSRB mô tả ở trên. CLI mặc định chỉ cần detector. Không cần tập ảnh để chạy video.

### Cách ghép ID

[video.py](video.py) đọc lần lượt từng khung hình, giữ tỷ lệ ảnh bằng cách đệm viền, gọi [CenterNet](detector.py) rồi đổi tọa độ về ảnh gốc. [SignTracker](tracking.py) xử lý theo thứ tự thời gian.

- Dự đoán vị trí bằng vận tốc ước tính từ các lần quan sát trước. Ghép một-một bằng thuật toán gán tuyến tính của SciPy. Chi phí kết hợp IoU, khoảng cách tâm chuẩn hóa theo kích thước biển và thời gian mất dấu. Hai khung khác nhóm, quá xa hoặc chênh kích thước quá lớn không được ghép.
- Lượt đầu ghép detections từ 0,30 trở lên. Mỗi khung mạnh còn dư bắt đầu một ID tạm. ID được hiển thị sau 2 lần phát hiện mạnh liên tiếp.
- Lượt hai dùng khung có điểm từ 0,15 đến dưới 0,30 để duy trì những ID đã xác nhận còn thiếu quan sát. Khung yếu không tạo ID mới.
- Khi mất dấu, giữ ID trong tối đa 8 khung hình liên tiếp. Chỉ vẽ và xuất vị trí khi có quan sát phù hợp. Một ID có thể bị ngắt nếu biển bị che lâu, đổi nhóm, ra khỏi hình hoặc camera chuyển cảnh. Số ID đã xác nhận có thể khác số biển vật lý.
- Nếu bật CNN, cắt thêm 20% viền mỗi phía, đọc tên khi chưa có phiếu hoặc mỗi 5 lần quan sát. Chỉ cộng phiếu khi lớp chi tiết cùng nhóm với detector. Trọng số phiếu bằng tích điểm CNN và điểm detection. Tên có tổng điểm cao nhất được hiển thị. Phần trăm trên video là **điểm detector**.

### CLI và đầu ra

```bash
detection/.venv/bin/python -m demo.video duong_pho.mp4 --classify \
  --output-dir detection/outputs/chuyen_di_01 \
  --high 0.30 --low 0.15 --min-hits 2 --max-gap 8
```

Chọn thư mục đầu ra mới để tránh ghi đè. Với máy Windows dùng `.venv\Scripts\python.exe` và viết lệnh trên một dòng. Để xử lý video mà không đọc tên chi tiết, bỏ `--classify`.

- `tracked.mp4` dùng H.264, không có âm thanh. Video xuất có FPS cố định theo tốc độ trung bình đầu vào, dùng 25 FPS nếu không xác định được. Với video có FPS biến đổi, thời điểm từng khung có thể lệch so với bản gốc. Mỗi chiều lẻ được đệm thêm một pixel.
- `tracks.json` chứa `frames` và `summary`. Mỗi phần tử có số khung `frame` bắt đầu từ 0, thời gian trên video xuất `time_s` và danh sách `tracks`. Mỗi track có `track_id`, `class_id` (0–3), `group`, `fine_class_id` (0–42 hoặc null), `label`, `confidence` và `bbox_xyxy` tính theo pixel. Khung hình không có ID đã xác nhận trả danh sách rỗng.

Đây là xử lý tệp video offline trên CPU. Kiểm tra chức năng bằng clip phóng to từ ảnh `00367.ppm` của GTSDB cho thấy 4 ID ổn định từ khung thứ hai đến khung 48. Chưa đo IDF1 hay số lần đổi ID trên video đường phố có nhãn theo thời gian.

### API video

- `POST /api/videos?classify=true` nhận multipart `file`, trả HTTP 202 và `id`.
- `GET /api/videos/{id}` trả trạng thái `running`, `done`, `cancelled` hoặc `error`. Khi xử lý có `frames`, `total` (0 nếu chưa biết) và `track_count`.
- `DELETE /api/videos/{id}` yêu cầu hủy công việc đang chạy.
- Sau khi hoàn tất, lấy `GET /api/videos/{id}/tracked.mp4` hoặc `GET /api/videos/{id}/tracks.json`.

## API ảnh

- `GET /api/health`: trạng thái mô hình.
- `POST /api/predict`: multipart field `file`; trả về `prediction`, `top5`,
  `image`, `inference_ms`, `model`, `device`.
- `GET /api/samples`: các ảnh mẫu local có sẵn.

Upload triển khai bằng [FastAPI UploadFile](https://fastapi.tiangolo.com/tutorial/request-files/).

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Kiểm tra API phân loại với checkpoint thật, đối chiếu ảnh mẫu với dự đoán test đã lưu,
ảnh xám, tệp hỏng, ảnh vượt giới hạn và các tài nguyên giao diện.
TestClient dùng `httpx`; khi dựng môi trường mới, cài thêm `pip install httpx`.
