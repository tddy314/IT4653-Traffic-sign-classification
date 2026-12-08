# SignLab — Demo phân loại biển báo

FE dùng HTML/CSS/JavaScript, BE dùng FastAPI và PyTorch. Một server phục vụ cả
giao diện và API. Demo chạy **local**, không cần Colab hoặc GPU.

## Chạy demo

Từ thư mục gốc `D:\desktop\learning\DL\BTL`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

Mở **http://127.0.0.1:8000**. Dừng server bằng Ctrl+C. API docs ở `/docs`.

Nếu cài trên máy khác, tạo môi trường và cài thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
```

Đặt ZIP `cnn_improved_20261207T062927488806Z.zip` trong
`outputs/classification/`. Backend đọc trực tiếp `best_model.pt` từ ZIP,
kiểm tra checksum của checkpoint đã chọn và nạp mô hình một lần lúc khởi động.
Biến môi trường `GTSRB_CHECKPOINT` có thể trỏ tới bản sao cùng checkpoint dạng
`.pt` hoặc ZIP ở vị trí khác. Không cần dataset để tải ảnh lên; các nút ảnh mẫu
chỉ hiện nếu có dữ liệu GTSRB local.

## Luồng demo

1. Tải hoặc kéo thả ảnh JPG, PNG, WebP, BMP (tối đa 10 MB, 20 triệu pixel).
2. Nhấn **Phân loại ảnh**.
3. Xem tên biển báo tiếng Việt, ClassId, top 5 điểm softmax và thời gian suy luận.

Đầu vào là **một biển báo được chụp/cắt tương đối sát**. Ảnh được xoay theo EXIF
nếu có, chuyển RGB, resize bilinear 32×32 và chia 255. Không augmentation.
Mô hình ở eval mode, tắt Dropout và dùng thống kê BatchNorm đã học.

Chưa phát hiện vị trí, chưa xử lý nhiều biển báo, video hoặc webcam. Mô hình
luôn chọn trong 43 lớp GTSRB, kể cả ảnh ngoài phân phối; điểm softmax chưa
hiệu chỉnh và không phải xác suất đúng đã được kiểm chứng. Các tên tiếng Việt
diễn giải các lớp biển báo Đức trong dataset, không mở rộng tập lớp sang biển báo Việt Nam.
Ảnh upload được xử lý trong bộ nhớ, không lưu thành lịch sử trên server.

## API

- `GET /api/health`: trạng thái mô hình.
- `POST /api/predict`: multipart field `file`; trả về `prediction`, `top5`,
  `image`, `inference_ms`, `model`, `device`.
- `GET /api/samples`: các ảnh mẫu local có sẵn.

Upload triển khai bằng [FastAPI UploadFile](https://fastapi.tiangolo.com/tutorial/request-files/).

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Kiểm tra API với checkpoint thật, đối chiếu ảnh mẫu với dự đoán test đã lưu,
ảnh xám, tệp hỏng, ảnh vượt giới hạn và các tài nguyên giao diện.
TestClient dùng `httpx`; khi dựng môi trường mới, cài thêm `pip install httpx`.
