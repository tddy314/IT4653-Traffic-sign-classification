# Mô hình phát hiện biển báo mạnh đến đâu?

**Kết luận ngày 16/12/2026 — Đủ mạnh để báo cáo đồ án và demo trên ảnh đường phố rõ, tương tự GTSDB.** Nên dùng bản **Colab, epoch 38** khi ưu tiên chất lượng. Trên 120 ảnh validation có 174 biển, bản này tìm đúng 164 biển, bỏ sót 10 và báo nhầm 5 lần. Bản mặc định trên máy chỉ tìm đúng 157 biển và báo nhầm 13 lần.

**Chưa đủ bằng chứng để triển khai trên camera thực tế.** Tập validation cũng là tập dùng để chọn mô hình. Biển nhỏ chiếm 8/10 trường hợp bỏ sót. Khi làm mờ ảnh trong thử nghiệm, số biển bị bỏ sót tăng từ 10 lên 43. Chưa có kết quả trên tập test độc lập, đường phố Việt Nam hoặc video từ camera đích.

| Mục tiêu | Đánh giá và cách chọn |
|---|---|
| Trình diễn phát hiện trên ảnh tĩnh | Dùng Colab ở ngưỡng 0,30 để tái hiện kết quả. Thử 0,35 nếu ưu tiên ít khung thừa. |
| Đọc tên chính xác của từng biển | Cần thêm bộ phân loại 43 lớp sau bước cắt ảnh. Với cách cắt sát khung, cả hai bước cùng đúng ở 155/174 biển. |
| Xử lý liên tục 25–30 hình/giây trên CPU đã đo | Chưa đạt. Bản Colab xử lý khoảng 7,7 ảnh/giây và bản mặc định khoảng 10,7 ảnh/giây khi đọc từng ảnh từ tệp. |
| Dùng ngoài điều kiện đã kiểm tra | Cần đo lại trên dữ liệu độc lập, đặc biệt với biển nhỏ, ảnh mờ, thiếu sáng và kiểu biển khác GTSDB. |

**Cách đọc** — Phần 1–3 giải thích kết quả và các lỗi. Phần 4–6 đi từ dữ liệu đến cách mạng học và dự đoán. Phần 7–9 trình bày cách nối với bộ phân loại, hướng cải thiện và lệnh chạy lại.

## 1. Đang dùng bản nào?

Một *checkpoint* là tệp lưu trọng số và cấu hình tại một vòng huấn luyện (epoch). Dự án có **hai tệp cùng tên** `best_detector.pt` thuộc hai lần huấn luyện khác nhau. Các đường dẫn sau tính từ thư mục `detection/`.

| Bản | Vị trí | Đầu vào (rộng × cao) | Batch khi học | Epoch |
|---|---|---:|---:|---:|
| Local tốt nhất, mặc định của CLI | `checkpoints/best_detector.pt` | 680 × 400 | 8 | 17/18 |
| Local cuối cùng | `checkpoints/last_detector.pt` | 680 × 400 | 8 | 18/18 |
| **Colab tốt nhất** | `checkpoints/best_detector.pt` bên trong `checkpoints/gtsdb_colab_results.zip` | 816 × 480 | 16 | 38/45 |

Đã nạp lại cả ba checkpoint bằng mã nguồn của dự án và chạy trên cùng 120 ảnh. Các chỉ số phát hiện khớp với số đã lưu khi làm tròn đến 4 chữ số thập phân. Tên “Colab” chỉ nguồn huấn luyện. Cả ba bản đều chạy lại được trên CPU.

| Checkpoint | Đúng / nhầm / sót | Precision | Recall | F1 | mAP@0,50 | mAP@0,50–0,95 |
|---|---:|---:|---:|---:|---:|---:|
| Local 17 | 157 / 13 / 17 | 92,35% | 90,23% | 91,28% | 93,23% | 61,12% |
| Local 18 | 157 / 11 / 17 | 93,45% | 90,23% | 91,81% | 92,61% | 60,37% |
| **Colab 38** | **164 / 5 / 10** | **97,04%** | **94,25%** | **95,63%** | **96,91%** | **67,74%** |

So với Local 17, Colab tìm thêm **7 biển**, giảm **8 báo nhầm** và tăng **6,62 điểm phần trăm** mAP@0,50–0,95. Độ phân giải, batch và số epoch đều thay đổi nên chưa thể tách riêng đóng góp của từng yếu tố.

### Hiểu các con số qua một ví dụ

Mỗi biển được người gán nhãn đánh dấu bằng một hình chữ nhật và một nhóm. Đó là *ground truth* (GT). Mô hình trả về khung dự đoán, nhóm và điểm tin cậy (*confidence*).

- **IoU** là diện tích giao chia diện tích hợp của hai khung. IoU bằng 1 khi khung trùng khít. Một dự đoán đúng (TP) ở bảng trên phải có điểm ≥ 0,30, đúng nhóm và IoU ≥ 0,50 với một GT chưa được ghép trong cùng ảnh.
- **FP** là khung dự đoán không ghép đúng. **FN** là biển thật chưa được phát hiện đúng. Sai nhóm có thể đồng thời tạo một FP và một FN.
- **Precision** trả lời “Trong các khung đã vẽ, bao nhiêu khung đúng?”. Colab đúng 164/169 = **97,04%**.
- **Recall** trả lời “Trong các biển có thật, tìm được bao nhiêu?”. Colab tìm được 164/174 = **94,25%**.
- **F1** là trung bình điều hòa của precision và recall, bằng `2 × TP / (2 × TP + FP + FN)`. Với Colab, F1 bằng **95,63%**.
- **AP** tóm tắt độ chính xác theo mức bao phủ khi xét các dự đoán từ điểm cao xuống thấp. **mAP@0,50** lấy trung bình AP của 4 nhóm ở IoU 0,50. **mAP@0,50–0,95** còn lấy trung bình trên 10 mức IoU cách nhau 0,05. Chỉ số sau yêu cầu khung ngày càng sát biển.

Ví dụ ở ảnh `00021.ppm`, GT là `Danger [825, 388, 877, 437]`. Colab trả về `Danger [825.00, 387.85, 876.97, 434.84]` với điểm 0,8819 và IoU 0,9523. Đây là một TP. Điểm 0,8819 dùng để xếp hạng và lọc khung, chưa được kiểm định như xác suất dự đoán đúng.

> **Khi trích số liệu trong báo cáo**, nên viết “mAP@0,50 đạt 96,91% trên validation nội bộ GTSDB, 4 nhóm”. Tỷ lệ ảnh mà Colab tìm đủ biển và không vẽ thừa khung là **106/120 = 88,33%** theo tiêu chí trên. Hai số đo hai việc khác nhau.

## 2. Mô hình còn sai ở đâu?

Từ đây, các bảng dùng **Colab 38**, confidence 0,30 và IoU ghép nhãn 0,50 trừ khi ghi khác.

### Theo loại biển

| Nhóm | GT | TP | FP | FN | Precision | Recall | AP@0,50 | AP@0,50–0,95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cấm (Prohibitory) | 80 | 80 | 4 | 0 | 95,24% | 100% | 99,84% | 79,25% |
| Cảnh báo (Danger) | 34 | 32 | 0 | 2 | 100% | 94,12% | 99,67% | 71,95% |
| Hiệu lệnh (Mandatory) | 27 | 24 | 1 | 3 | 96,00% | 88,89% | 94,64% | 54,90% |
| Khác (Other) | 33 | 28 | 0 | 5 | 100% | 84,85% | 93,49% | 64,87% |

**Nhóm Khác** chiếm một nửa số biển bỏ sót. **Hiệu lệnh** có AP thấp nhất khi siết độ khít của khung. **Biển cấm** được tìm đủ trong mẫu này nhưng chiếm 4/5 báo nhầm. Với 27 biển hiệu lệnh, chỉ một trường hợp đã làm recall thay đổi khoảng 3,7 điểm phần trăm.

### Theo kích thước và độ khít của khung

Phân nhóm theo diện tích GT trên ảnh gốc 1360 × 800, tính bằng `(x2 − x1) × (y2 − y1)`. Mỗi ô ghi số biển tìm đúng trên tổng số biển thật.

| Diện tích trên ảnh gốc | Local 17, IoU ≥ 0,50 | Colab, IoU ≥ 0,50 | Colab, IoU ≥ 0,75 |
|---|---:|---:|---:|
| Nhỏ, dưới 32² px² | 42/57 (73,68%) | 49/57 (85,96%) | 41/57 (71,93%) |
| Vừa, từ 32² đến dưới 96² px² | 109/111 (98,20%) | 109/111 (98,20%) | 102/111 (91,89%) |
| Lớn, từ 96² px² | 6/6 | 6/6 | 6/6 |
| **Tất cả** | **157/174** | **164/174** | **149/174** |

Toàn bộ mức tăng ròng 7 TP so với Local 17 nằm ở nhóm biển nhỏ. Khi siết IoU từ 0,50 lên 0,75, Colab mất 15 TP. Chỉ có 6 biển lớn, nên kết quả 6/6 còn ít bằng chứng để suy rộng. Trên 19 ảnh không có nhãn biển, Colab báo nhầm ở 1 ảnh và Local 17 ở 4 ảnh.

### Các ảnh nên mở khi xem lỗi

| Ảnh | Quan sát từ dự đoán và nhãn |
|---|---|
| `00367.ppm` | Tìm đủ 4 biển cấm, điểm từ 0,793 đến 0,932. Đây là ví dụ tốt để minh họa nhiều biển trong một cảnh. |
| `00092.ppm` | Một biển thuộc nhóm Khác có khung khá sát (IoU 0,869) nhưng điểm 0,296 nên bị lọc. Cùng ảnh có một khung biển cấm điểm 0,608 không giao GT nào. |
| `00081.ppm` | Biển hiệu lệnh chỉ 16 × 22 px. Trong các ứng viên còn lại từ 0,05, không có khung nào đạt IoU trên 0,10 với biển này. |
| `00202.ppm` | Biển STOP 48 × 48 px thuộc nhóm Khác. Có khung đúng nhóm với IoU 0,601 nhưng điểm chỉ 0,078. Giảm ngưỡng xuống 0,25 vẫn bỏ sót. |
| `00409.ppm` | Ảnh không có GT, mô hình trả một khung biển cấm điểm 0,362. Nên xem lại ảnh và nhãn trước khi dùng làm mẫu âm để huấn luyện. |

## 3. Chọn ngưỡng, kiểm tra ảnh khó và đo tốc độ

### Ngưỡng tin cậy

Giữ nguyên trọng số, IoU ghép nhãn 0,50 và NMS 0,50. Thay đổi duy nhất là điểm tối thiểu để giữ một dự đoán.

| Ngưỡng | TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0,20 | 167 | 20 | 7 | 89,30% | 95,98% | 92,52% |
| 0,25 | 166 | 12 | 8 | 93,26% | 95,40% | 94,32% |
| **0,30** | **164** | **5** | **10** | **97,04%** | **94,25%** | **95,63%** |
| **0,35** | **163** | **2** | **11** | **98,79%** | **93,68%** | **96,17%** |
| 0,40 | 162 | 1 | 12 | 99,39% | 93,10% | 96,14% |
| 0,50 | 153 | 1 | 21 | 99,35% | 87,93% | 93,29% |

Giữ **0,30** để đối chiếu báo cáo gốc. Ở **0,35**, mô hình bỏ sót thêm 1 biển nhưng bớt 3 lần báo nhầm. Đây là mức có F1 cao nhất trong bảng. Nếu mục tiêu là đề xuất vùng để người dùng duyệt, giảm xuống **0,25** tìm thêm 2 biển so với mặc định, đổi lại có thêm 7 báo nhầm. Cần chốt ngưỡng trước khi đánh giá trên tập test mới.

### Ảnh tối và ảnh mờ

Chạy lại từng phép thử riêng trên toàn bộ 120 ảnh sau khi đưa về 816 × 480, giữ nguyên nhãn và ngưỡng.

| Điều kiện | TP / FP / FN | Precision | Recall | F1 | mAP@0,50 |
|---|---:|---:|---:|---:|---:|
| Gốc | 164 / 5 / 10 | 97,04% | 94,25% | 95,63% | 96,91% |
| Nhân ba kênh RGB với 0,5 trước chuẩn hóa | 162 / 5 / 12 | 97,01% | 93,10% | 95,01% | 96,34% |
| Làm mờ Gaussian 9 × 9, σ = 1,5 px | 131 / 3 / 43 | 97,76% | 75,29% | 85,06% | 83,35% |

Khi ảnh mờ, mô hình vẫn có precision cao vì nó trả ít khung hơn, nhưng **bỏ sót gần 1 trong 4 biển**. Recall của nhóm Khác chỉ còn 19/33 và Hiệu lệnh còn 16/27. Đây là biến đổi nhân tạo trên cùng ảnh, chưa mô phỏng đầy đủ cảnh đêm, nhiễu cảm biến hay nhòe do chuyển động.

### Tốc độ trên máy kiểm tra

CPU Intel Core i7-12650H, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, 4 luồng, mỗi lần một ảnh. Sau 5 lần chạy làm nóng, đo 120 lần gọi `TrafficSignPredictor.predict_image()` bằng `time.perf_counter()`.

| Bản | Trung bình | Trung vị | P95 | Ảnh/giây |
|---|---:|---:|---:|---:|
| Local 17 | 93,2 ms | 92,6 ms | 99,0 ms | 10,7 |
| Colab 38 | 129,9 ms | 130,4 ms | 137,6 ms | 7,7 |

P95 nghĩa là 95% lượt chạy hoàn tất trong khoảng thời gian đó hoặc nhanh hơn. Phép đo gồm đọc PPM, tiền xử lý, chạy mạng và giải mã. Chưa tính nạp checkpoint, phân loại 43 lớp, vẽ ảnh, lưu tệp hay giao tiếp web. Không có phép đo GPU trong lần kiểm tra này.

## 4. Mô hình học từ dữ liệu nào?

**GTSDB** cung cấp ảnh toàn cảnh đường phố và tọa độ biển. Detector học cách trả lời “biển ở đâu và thuộc nhóm nào?”. **GTSRB** cung cấp ảnh từng biển cho bài toán phân loại chi tiết. Chẳng hạn, phát hiện một biển cấm và phân biệt giới hạn tốc độ 30 với 50 km/h là hai bước riêng.

### Từ nhãn gốc đến tập huấn luyện

[preprocess.py](src/preprocess.py) đọc các dòng `tên_ảnh;x1;y1;x2;y2;ID` trong `data_gtsdb/gt.txt`. Tọa độ tính theo pixel từ góc trên trái. Mã kiểm tra biên ảnh, bỏ một dòng trùng ở `00340.ppm`, rồi dùng [config.py](src/config.py) để gộp 43 mã chi tiết thành 4 nhóm. Từ 852 dòng còn 851 khung duy nhất.

| ID đầu ra | Nhóm | Mã chi tiết gốc | Train | Validation |
|---:|---|---|---:|---:|
| 0 | Cấm | 0–5, 7–10, 15, 16 | 316 | 80 |
| 1 | Cảnh báo | 11, 18–31 | 122 | 34 |
| 2 | Hiệu lệnh | 33–40 | 87 | 27 |
| 3 | Khác | 6, 12–14, 17, 32, 41, 42 | 152 | 33 |
| | **Tổng số biển** | | **677** | **174** |

Nhóm Khác bao gồm các hình dạng rất khác nhau như STOP, nhường đường và hết hạn chế. Cách gọi nhóm trong báo cáo bám theo mã dữ liệu. Ví dụ ID chi tiết 17 (cấm đi vào) thuộc nhóm Khác.

| Tập | Ảnh có biển | Ảnh nền | Tổng ảnh |
|---|---:|---:|---:|
| Huấn luyện | 405 | 75 | 480 |
| Validation | 101 | 19 | 120 |
| Tổng | 506 | 94 | 600 |

- Cả 600 cảnh đều có kích thước 1360 × 800. Chiều rộng trung vị của khung là 38 px, chiều cao trung vị 37 px. Ảnh nền giúp mạng học cách tránh phát hiện nhầm.
- Mã chia dữ liệu theo **ảnh** với seed 42. Mỗi ảnh được xếp theo nhóm biển hiếm nhất hiện diện trong ảnh hoặc nhóm nền. Sau khi trộn từng nhóm, khoảng 20% được dành cho validation.
- Đã tạo lại danh sách từ dữ liệu gốc và đối chiếu khớp cả `train.json` lẫn `val.json`. Tất cả 600 tệp PPM có SHA-256 khác nhau. Kiểm tra này chỉ loại trừ tệp trùng từng byte. Cách chia hiện tại vẫn có thể đưa các cảnh gần giống nhau hoặc cùng tuyến đường vào hai tập.

### Ảnh đi vào mạng như thế nào?

[dataset.py](src/dataset.py) chuyển ảnh sang RGB, thay đổi kích thước bằng nội suy song tuyến tính, chia giá trị pixel cho 255 rồi chuẩn hóa từng kênh theo `(giá trị − trung bình) / độ lệch chuẩn`. Các giá trị ImageNet lần lượt là `(0.485, 0.456, 0.406)` và `(0.229, 0.224, 0.225)`.

Chỉ khi huấn luyện, mã thay đổi độ sáng và tương phản trong khoảng 0,8–1,2 lần, độ bão hòa màu 0,85–1,15 lần. Với xác suất 65%, ảnh được thu phóng 0,8–1,15 lần rồi cắt hoặc đệm. Khung sau cắt phải còn ít nhất 45% diện tích đã thu phóng và mỗi cạnh ít nhất 8 px. Không lật ngang vì có thể làm đảo mũi tên hoặc chữ số.

Hai đầu vào đều giữ tỷ lệ 1,7 của GTSDB. [infer.py](src/infer.py) co giãn thẳng ảnh mới về kích thước checkpoint. Ảnh dọc hoặc ảnh quá rộng có thể làm biển tròn bị kéo thành hình bầu dục.

## 5. CenterNet tìm và vẽ khung ra sao?

Mạng [TrafficSignCenterNet](src/model.py) xử lý cả ảnh trong một lượt. Mỗi biển được mô tả bằng **tâm, kích thước và nhóm**. Cách này gọi là *anchor-free* vì mạng dự đoán trực tiếp từ tâm thay vì cần một danh sách khung mẫu có sẵn.

```text
Ảnh RGB 1360 × 800
        ↓ thu nhỏ và chuẩn hóa
Ảnh 816 × 480
        ↓ ResNet-18 trích đặc trưng ở 4 mức
C2 (chi tiết)     C3         C4         C5 (ngữ cảnh)
 ↓                ↓          ↓          ↓
P2        ←       P3    ←    P4    ←    P5     FPN kết hợp các mức
 ↓
Lưới 204 × 120, mỗi ô có 64 đặc trưng
 ├── hm_logits  → tâm và nhóm nào có điểm cao?
 ├── wh         → biển rộng và cao bao nhiêu?
 └── off        → tâm lệch bao nhiêu so với gốc ô?
        ↓ giải mã, loại khung trùng, đổi về tọa độ ảnh gốc
Danh sách khung [x1, y1, x2, y2], nhóm, điểm tin cậy
```

### Ba khối chính

**1. ResNet-18 trích đặc trưng.** Lớp nông giữ chi tiết vị trí và đường viền. Lớp sâu tổng hợp thông tin từ vùng ảnh rộng hơn. Backbone dùng trọng số khởi tạo ImageNet và được tinh chỉnh trong quá trình học. Dự án tự xây dựng detector bằng PyTorch với backbone từ torchvision.

**2. FPN kết hợp đặc trưng.** Các phép tích chập 1 × 1 đưa mỗi mức về 64 kênh. FPN phóng lớn mức sâu, cộng với mức nông tương ứng và làm mượt bằng tích chập 3 × 3, BatchNorm và ReLU. Ba nhánh dự đoán cùng đọc một bản đồ P2 có độ phân giải cao.

| Mức đã kiểm tra khi chạy mạng | Bước lấy mẫu | Rộng × cao × kênh của bản Colab |
|---|---:|---:|
| C2 | 4 | 204 × 120 × 64 |
| C3 | 8 | 102 × 60 × 128 |
| C4 | 16 | 51 × 30 × 256 |
| C5 | 32 | 26 × 15 × 512 |
| P2 | 4 | 204 × 120 × 64 |

Bước lấy mẫu (*stride*) 4 nghĩa là hai ô liền nhau cách nhau 4 pixel trên ảnh đầu vào. Một biển rộng 16 px trong cảnh gốc chỉ còn 9,6 px sau khi thu nhỏ, tương đương 2,4 ô trên P2. Với Local, nó còn 8 px, tương đương 2 ô. Sai lệch vài pixel có thể làm giảm mạnh IoU của biển nhỏ.

**3. Ba nhánh dự đoán.** Mỗi nhánh có tích chập 3 × 3, BatchNorm, ReLU rồi tích chập 1 × 1 để tạo đầu ra.

| Nhánh | Số kênh | Ý nghĩa tại một ô |
|---|---:|---|
| `hm_logits` | 4 | Sau sigmoid, mỗi nhóm có một bản đồ điểm cho vị trí tâm. Đỉnh cao là ứng viên có biển. |
| `wh` | 2 | Chiều rộng và cao theo đơn vị ô lưới. ReLU giữ hai giá trị không âm. |
| `off` | 2 | Phần lẻ của tọa độ tâm. Nhãn đích nằm trong [0, 1), đầu ra hồi quy không bị chặn cứng. |

Đếm trực tiếp có **11.460.424 tham số**, gồm 11.176.512 ở backbone, 172.416 ở FPN và 111.496 ở ba nhánh. Tệp checkpoint còn chứa trạng thái bộ tối ưu nên kích thước tệp lớn hơn phần trọng số dùng để dự đoán.

### Một khung đi từ ảnh gốc tới lưới rồi quay lại

Lấy GT của ảnh `00021.ppm` là `[825, 388, 877, 437]`. Khung rộng 52 px, cao 49 px, tâm ở `(851, 412.5)`.

1. Bản Colab nhân tọa độ với 0,6 rồi chia 4. Tâm trên lưới là `(127.65, 61.875)`.
2. Ô tâm là `(127, 61)`. Nhánh `off` học `(0.65, 0.875)` và `wh` học `(7.8, 7.35)`.
3. Khi giải mã, lấy tâm trên ảnh mạng bằng `(ô + off) × 4`. Mỗi góc bằng tâm cộng hoặc trừ nửa kích thước `wh × 4`. Chia các tọa độ cho 0,6 để quay lại ảnh gốc. Nếu dự đoán đúng các giá trị đích, ta thu lại đúng khung ban đầu.

[metrics.py](src/metrics.py) tìm các đỉnh cục bộ bằng max-pooling 3 × 3 trên từng kênh, chọn tối đa 50 đỉnh điểm cao nhất trên cả 4 nhóm, dựng khung và lọc theo điểm. Mã quy đổi tọa độ theo từng trục, cắt khung vào biên ảnh và bỏ khung có cạnh dưới 2 px.

Cuối cùng, **NMS** giữ khung điểm cao và loại khung cùng nhóm có IoU lớn hơn 0,50 với nó. NMS so *hai dự đoán* để khử trùng. IoU đánh giá so *dự đoán với GT* để chấm đúng sai. Hai ngưỡng này có cùng giá trị mặc định nhưng khác mục đích.

## 6. Quá trình huấn luyện và chọn checkpoint

### Mạng học từ sai số nào?

Ở ô chứa tâm, [dataset.py](src/dataset.py) vẽ một đỉnh Gaussian có giá trị 1 lên kênh đúng nhóm. Các ô lân cận nhận giá trị nhỏ dần, với bán kính phụ thuộc kích thước biển. Vị trí tâm, kích thước và phần lệch được lưu riêng để tính sai số hồi quy. Nếu hai tâm rơi cùng ô, mã chỉ giữ một mục tiêu hồi quy tại đó, ưu tiên khung diện tích lớn hơn.

[loss.py](src/loss.py) tính tổng sai số theo công thức **`L = L_heatmap + 0.1 × L_wh + L_offset`**.

| Thành phần | Cách tính và ý nghĩa |
|---|---|
| `L_heatmap` | Focal loss cải biên (α = 2, β = 4) tập trung vào tâm bị bỏ sót và nền dễ bị nhận nhầm. Các ô gần tâm thật chịu phạt nhẹ hơn vùng nền xa. |
| `L_wh` | Tổng sai lệch tuyệt đối (L1) của chiều rộng, chiều cao tại tâm thật, chuẩn hóa theo số tâm hợp lệ. |
| `L_offset` | L1 của độ lệch tâm theo hai trục, cũng chỉ tính ở tâm hợp lệ. |

Ảnh nền không có mục tiêu kích thước hay độ lệch. Nó vẫn góp phần phạt các đỉnh dự đoán sai trên bản đồ tâm. Trọng số 0,1 điều chỉnh đóng góp của sai số kích thước vào quá trình học, không phải ngưỡng tin cậy.

### Diễn biến lần huấn luyện Colab

[train.py](src/train.py) dùng AdamW, tốc độ học cơ sở 0,0005 cho FPN và các nhánh, 0,00025 cho backbone, weight decay 0,0001 và giới hạn chuẩn gradient ở 5. Với cấu hình 45 epoch, tốc độ học tăng dần trong 3 epoch đầu rồi giảm theo lịch cosine. Mã hỗ trợ huấn luyện hỗn hợp độ chính xác (AMP) trên CUDA.

| Epoch | Loss train | Loss validation | F1 ở 0,30 | mAP@0,50 | mAP@0,50–0,95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,8916 | 3,2879 | 0,00% | 3,56% | 1,41% |
| 10 | 0,6427 | 0,8490 | 84,57% | 89,06% | 56,07% |
| 30 | 0,3091 | 0,4780 | 95,98% | 96,83% | 65,94% |
| 31 | 0,3087 | 0,4998 | **96,21%** | 96,40% | 66,22% |
| **38** | 0,2579 | 0,4881 | 95,63% | **96,91%** | **67,74%** |
| 45 | 0,2333 | 0,4902 | 95,93% | 96,86% | 66,25% |

Điểm chọn checkpoint là `mAP@0.5 + 0.5 × mAP@0.5:0.95`. Epoch 38 đạt điểm 1,3078 và được lưu vào ZIP. Epoch 31 có F1 cao nhất ở ngưỡng mặc định theo nhật ký, nhưng ZIP chỉ có trọng số epoch 38. Vì vậy, đổi tiêu chí chọn mô hình có thể dẫn tới một epoch khác.

Sau epoch 30, loss train tiếp tục giảm trong khi loss validation quanh 0,48–0,50 ở các mốc trên. Đây là dấu hiệu lợi ích từ việc học thêm đang giảm. Chưa đủ cơ sở để kết luận mô hình sẽ tốt hơn nếu tăng số epoch.

### Độ tin cậy của phép đo

- [run_validation](src/train.py) giải mã từ điểm 0,05 để tính AP. Precision, recall và F1 được tính riêng theo ngưỡng vận hành. Vì vậy đổi ngưỡng từ 0,30 sang 0,35 chỉ thay đổi các chỉ số tại ngưỡng đó.
- Mã tự tính AP nội suy 101 điểm và giới hạn 50 ứng viên mỗi ảnh. Hàm `compute_ap_101` chèn điểm precision 1 tại recall 0. Khi tính lại trên cùng dự đoán bằng cách lấy precision lớn nhất ở các recall đạt yêu cầu, bỏ điểm chèn đó, mAP@0,50 giữ ở 96,91% và mAP@0,50–0,95 thay đổi từ 67,74% xuống 67,67%. Bảng chính giữ số của dự án để đối chiếu.
- Tập validation được sử dụng nhiều lần để chọn epoch, so sánh các bản và thử ngưỡng. Các kết quả là **đánh giá nội bộ**. Muốn so với mô hình khác, cần cùng dữ liệu, nhóm nhãn và quy trình chấm.

## 7. Từ khung phát hiện đến tên biển cụ thể

Trong workspace, [demo/detector.py](../demo/detector.py) có thể nhận thêm một [Classifier](../demo/model.py). Với mỗi khung, mã làm tròn tọa độ, cắt từ ảnh gốc rồi chuyển vùng đó về 32 × 32 cho CNN dự đoán một trong 43 ID. [API hiện tại](../demo/app.py) gọi trực tiếp bộ phân loại trong `/api/predict`. Phép thử dưới đây thực hiện riêng trên các khung của detector.

Để tách lỗi hai bước, lấy 164 khung Colab đã ghép đúng nhóm và IoU ≥ 0,50 ở ngưỡng 0,30. So sánh ID có điểm cao nhất của CNN với `fine_class_id` của GT tương ứng.

| Cách cắt để đưa vào CNN | Đúng ID trên 164 khung đã khớp | Đúng cả hai bước trên 174 biển thật |
|---|---:|---:|
| Cắt sát khung như mã demo | 155/164 | 155/174 (89,08%) |
| Mở rộng 5% mỗi phía | 162/164 | 162/174 (93,10%) |
| Mở rộng 20% mỗi phía | 163/164 | 163/174 (93,68%) |

Với viền 20%, mỗi bên trái và phải thêm 0,2 lần chiều rộng, trên và dưới thêm 0,2 lần chiều cao, giới hạn trong ảnh gốc. Cách này có thể giữ lại chi tiết sát mép biển. **Phần viền chỉ dùng để cắt ảnh cho CNN**, không thay đổi khung chấm IoU.

Với cách cắt sát, detector bỏ sót 10 biển và CNN phân loại sai thêm 9 biển. Tỷ lệ đúng cả hai bước tính trên biển thật, chưa phạt riêng 5 khung báo nhầm. Viền 20% là một phương án thử trên validation, có thể lẫn biển lân cận khi cảnh đông. Cần xác nhận trên ảnh mới trước khi dùng làm mặc định.

## 8. Nên cải thiện gì trước?

1. **Chọn đúng trọng số khi demo.** Dùng bản Colab ở đường dẫn riêng, ghi rõ epoch và ngưỡng. Giữ Local 17 để so tốc độ. Hai tệp có cùng tên nên cần tránh giải nén đè lên nhau.
2. **Lập tập test độc lập.** Tách theo tuyến đường hoặc phiên quay, có cả cảnh không biển. Cố định checkpoint và ngưỡng trước khi chấm. Nếu dùng ở Việt Nam, rà lại danh sách loại biển và gán nhãn ảnh từ camera dự định sử dụng.
3. **Ưu tiên biển nhỏ và ảnh mờ.** Thử bổ sung mẫu thật, tăng cường mờ nhẹ khi học hoặc tăng độ phân giải. Thay từng yếu tố một. Đối chiếu recall biển nhỏ, số báo nhầm trên ảnh nền, mAP@0,50–0,95 và độ trễ P95 với bản Colab.
4. **Kiểm tra đầu ra cuối cùng.** Với demo đọc tên biển, so sánh cắt sát và thêm viền trên tập mới. Báo cáo riêng số biển đúng vị trí, đúng ID và số khung thừa. Với video, đo cả đọc khung hình, detector, CNN và hiển thị trên thiết bị đích.

## 9. Cách chạy lại mà vẫn giữ bản gốc

Các khối lệnh Bash dưới đây bắt đầu từ **thư mục gốc dự án**, dùng môi trường `detection/.venv` có [các thư viện detection](requirements.txt). Máy kiểm tra có sẵn `data_gtsdb/`, `data/processed/` và `checkpoints/`. Các thư mục này được [bỏ qua trong Git](.gitignore) nên bản clone mới cần bổ sung dữ liệu và trọng số. Nếu đã có ảnh và `gt.txt` nhưng thiếu danh sách chia tập, chạy `(cd detection && .venv/bin/python -m src.preprocess)`.

### Chạy một ảnh với bản Colab

```bash
cd detection
workdir=$(mktemp -d)
unzip -j checkpoints/gtsdb_colab_results.zip checkpoints/best_detector.pt -d "$workdir"
.venv/bin/python -m src.infer --device cpu \
  --checkpoint "$workdir/best_detector.pt" --input data_gtsdb/00021.ppm \
  --conf-threshold 0.30 --output-dir "$workdir/inference"
```

Kết quả nằm trong `$workdir/inference/predictions.json` và `pred_00021.png`. Đổi tên ảnh thành `00092.ppm` để xem trường hợp có cả bỏ sót và báo nhầm. Để chạy bản Local 17, truyền `--checkpoint checkpoints/best_detector.pt` khi đang ở thư mục `detection/`.

### Tái hiện bảng chính, thử ngưỡng và ảnh khó

Đoạn này dùng `num_workers=0` để chạy được trong môi trường hạn chế tạo tiến trình phụ. Nó in kết quả ra màn hình và tự dọn bản giải nén tạm. Phép giảm sáng được viết tương đương trên tensor đã chuẩn hóa.

```bash
cd detection
.venv/bin/python - <<'PY'
import json
import tempfile
import zipfile
from pathlib import Path
import torch
from torchvision.transforms.functional import gaussian_blur
from src.config import DetectorConfig, IMAGENET_MEAN, IMAGENET_STD
from src.dataset import build_dataloaders
from src.loss import CenterNetCriterion
from src.metrics import evaluate_detections
from src.train import load_trained_detector, run_validation

torch.set_num_threads(4)
device = torch.device("cpu")

def batches(loader, mode):
    for batch in loader:
        x = batch["image"]
        if mode == "dark":
            ratio = torch.tensor(IMAGENET_MEAN) / torch.tensor(IMAGENET_STD)
            batch["image"] = 0.5 * (x - ratio[None, :, None, None])
        elif mode == "blur":
            batch["image"] = gaussian_blur(x, [9, 9], [1.5, 1.5])
        yield batch

with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile("checkpoints/gtsdb_colab_results.zip") as z:
        colab = z.extract("checkpoints/best_detector.pt", tmp)
    for path in ["checkpoints/best_detector.pt", "checkpoints/last_detector.pt", colab]:
        model, ck = load_trained_detector(Path(path), device)
        c = ck["config"]
        cfg = DetectorConfig(input_width=c["input_width"], input_height=c["input_height"],
                             batch_size=c["batch_size"], num_workers=0)
        _, loader = build_dataloaders(cfg)
        modes = ["original", "dark", "blur"] if path == colab else ["original"]
        for mode in modes:
            _, metrics, rows = run_validation(model, batches(loader, mode),
                                              CenterNetCriterion(), cfg, device)
            print(path, ck["epoch"], mode, json.dumps(metrics, indent=2))
            if mode == "original" and path == colab:
                preds = [r["pred"] for r in rows]
                gts = [dict(boxes=r["gt_boxes"], labels=r["gt_labels"]) for r in rows]
                for threshold in [0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
                    m = evaluate_detections(preds, gts, op_conf_threshold=threshold)
                    print(threshold, m["total_tp"], m["total_fp"], m["total_fn"], m["f1"])
PY
```

### Nguồn để đối chiếu

- Mã kiểm tra tại commit `f00300c`. [Notebook Colab](colab_train_detection.ipynb) mô tả quy trình huấn luyện. [evaluate.py](src/evaluate.py) và [visualize.py](src/visualize.py) tạo báo cáo JSON cùng ảnh so sánh GT và dự đoán.
- Lịch sử và báo cáo của Local nằm tại `outputs/training_history.json` và `outputs/eval/evaluation_report.json`. Bản Colab lưu hai đường dẫn tương ứng bên trong ZIP. Các phép đo theo kích thước, ngưỡng, độ mờ, tốc độ và cách cắt là kiểm tra bổ sung trong lần đánh giá này.
- Có thể phân biệt hai tệp `best_detector.pt` bằng 12 ký tự đầu của SHA-256. Local 17 là `8155945da703`, Colab 38 sau khi giải nén là `765915d32837`.
