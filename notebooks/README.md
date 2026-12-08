# Notebook EDA GTSRB

## Đánh giá cuối cùng trên test

Mở `04_gtsrb_evaluation.ipynb`, chọn cùng kernel Colab của notebook 03 nếu phiên
còn hoạt động và chạy Run All. Notebook nạp ba checkpoint đã chốt, kiểm tra
manifest và pixel test, rồi xuất accuracy, macro-F1, báo cáo từng lớp, confusion
matrix và ảnh dự đoán sai. Không huấn luyện lại. Mô hình chọn theo validation
là `cnn_improved_weighted`; không chọn lại hoặc chỉnh cấu hình bằng kết quả test.

Nếu chạy trong phiên mới, đặt ba ZIP riêng vào `/content/outputs/classification/`
hoặc chỉnh `RESULT_SOURCES` trong notebook; các đường dẫn phải tồn tại trên máy
chạy kernel. Dữ liệu GTSRB tự tải nếu thiếu. Ô cuối xuất kết quả; Ctrl+S rồi chạy
trong terminal local:

```powershell
python scripts/save_colab_results.py --notebook notebooks/04_gtsrb_evaluation.ipynb --output-dir outputs/evaluation
```

## CNN cải tiến

Mở `03_gtsrb_train_cnn_improved.ipynb`, chọn runtime GPU rồi chạy **Run All**.
Mặc định huấn luyện một cấu hình với augmentation chỉ trên train, BatchNorm,
Dropout và ReduceLROnPlateau. Sử dụng cùng split ID `870e38085b4b3169` với baseline;
nếu có manifest thì kiểm tra và dùng lại, nếu chưa có thì tái tạo rồi đối chiếu ID.

- `USE_CLASS_WEIGHTS=False`: lượt CNN cải tiến thông thường.
- Đổi thành `True` và chạy lại để thử thêm trọng số lớp; kết quả lưu riêng.
- `RUN_TEST_EVALUATION=False`: đánh giá chi tiết validation trước, chưa chạy test.
- Chọn cấu hình theo validation, sau đó bật `RUN_TEST_EVALUATION=True` và chạy lại
  từ mục 7 để đánh giá checkpoint hiện tại mà không huấn luyện lại.
- Với checkpoint phiên trước: đặt `RUN_TRAINING=False`,
  `EVALUATION_CHECKPOINT` thành đường dẫn tệp, chuẩn bị dữ liệu/split và chạy mục 7.
- `USE_DRIVE=True` giữ checkpoint qua các phiên Colab. Ô cuối đóng gói ZIP kết quả.

Ngân sách ban đầu vẫn tối đa 20 epoch, batch 128 như baseline. Mạng tự huấn luyện
từ đầu, không dùng pretrained. Các kết quả baseline trong bảng so sánh là tham
chiếu của lượt đã chạy; notebook mới không có output huấn luyện được dựng sẵn.

## Huấn luyện CNN cơ sở

Mở `02_gtsrb_train_cnn_baseline.ipynb`. Mặc định `RUN_TRAINING=True`: chạy
**Run All** để kiểm tra môi trường/dữ liệu, huấn luyện CNN cơ sở rồi đánh giá.
Notebook yêu cầu GPU CUDA cho lượt train mặc định và dừng sớm nếu chưa có GPU.
Đặt `RUN_TRAINING=False` nếu chỉ muốn kiểm tra môi trường, split và forward/backward.

Notebook chọn checkpoint theo validation macro-F1, chỉ đánh giá test sau đó.
Train/validation chia theo nhóm ảnh; giữ nguyên test và mặc định loại nhóm train
có ảnh trùng pixel với test. Manifest được lưu để tái sử dụng cho các mô hình sau.

Trên máy cá nhân, cài thêm bằng:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
```

Colab dùng PyTorch của runtime hiện tại. `USE_DRIVE=True` cho phép giữ kết quả
qua các phiên; mặc định kết quả nằm trong `/content/outputs/classification/`.
Notebook chưa hỗ trợ resume đầy đủ trạng thái huấn luyện sau khi runtime ngắt.
Ô cuối tạo ZIP chứa checkpoint, lịch sử, chỉ số test, biểu đồ và manifest chia tập
để tải về và gửi phân tích; không đưa dữ liệu ảnh gốc vào ZIP.

Mở `01_gtsrb_eda.ipynb` trong VS Code hoặc Jupyter, chọn Python của dự án tại
`../.venv/Scripts/python.exe`, rồi chạy **Run All** từ trên xuống.

Notebook tự tìm `data/raw/gtsrb` từ thư mục làm việc và các thư mục cha. Có thể
mở từ thư mục gốc dự án hoặc `notebooks/`.

## Google Colab

Chạy ô thiết lập có hàm `find_root()` trước các ô phân tích. Nếu chưa có dữ liệu,
notebook tự tải GTSRB từ Kaggle vào `/content/data/raw/gtsrb`. Kết quả được ghi
vào `/content/outputs/eda/`. Máy Colab không tự truy cập dữ liệu ở ổ D: của máy
cá nhân; `/content` cũng là bộ nhớ tạm của phiên, vì vậy cần tải kết quả về hoặc
sao lưu trước khi kết thúc phiên.

## Môi trường

Môi trường `.venv` hiện tại sử dụng lại các thư viện phân tích đã cài ở Python
gốc và cài các thư viện Jupyter bổ sung trong dự án. Để tạo một môi trường độc
lập trên máy khác, chạy từ thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt
```

## Kết quả

- Các bảng CSV và bản tổng hợp: `outputs/eda/`.
- Biểu đồ PNG: `outputs/eda/figures/`.
- Kết luận tự động từ kết quả chạy: `outputs/eda/eda_summary.md`.
- `FULL_IMAGE_SCAN = True` quét toàn bộ ảnh; đặt `False` để chạy thử bằng mẫu.

Mỗi lần chạy sẽ ghi lại các kết quả trong `outputs/eda/`. Notebook không sửa
dữ liệu gốc, chưa chia validation, chưa augmentation và chưa huấn luyện mô hình.
