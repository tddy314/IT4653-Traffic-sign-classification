# Phân loại biển báo giao thông — GTSRB

Notebook EDA, huấn luyện và đánh giá nằm trong `notebooks/`.

## Demo phân loại ảnh

Chạy tại thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe -m uvicorn demo.app:app --host 127.0.0.1 --port 8000
```

Mở **http://127.0.0.1:8000** để tải ảnh và phân loại. Demo dùng CNN cải tiến
không trọng số, chạy trên CPU local. Xem [hướng dẫn FE/BE](demo/README.md)
để cài thư viện và biết định dạng checkpoint. Phần phát hiện vị trí biển báo
sẽ thực hiện sau.
