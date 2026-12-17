# Từ ảnh đường phố GTSDB đến bộ phát hiện biển báo YOLO11s

**Nhật ký kỹ thuật ngày 16/12/2026 · IT4653 · Phần Detection**

Tài liệu này ghi lại cách tôi khảo sát dữ liệu, phát hiện các sai lệch, xây dựng bộ huấn luyện và kiểm thử trên máy local. Để hiểu các quyết định kỹ thuật, có thể lần theo hai ảnh xuyên suốt tài liệu. Ảnh **00000** cho thấy cách chuyển một dòng nhãn thành box YOLO. Ảnh **00536** có một biển chỉ rộng 17 pixel, giúp giải thích tại sao cần thử hai độ phân giải.

> **Trạng thái bàn giao.** Đã chuẩn bị dữ liệu, kiểm tra đủ 900 ID và chạy thử YOLO11s trên CPU với số ảnh nhỏ. Chưa huấn luyện chính thức trên GPU, chưa đánh giá mô hình trên test. Các số liệu bên dưới mô tả dữ liệu thật, phép tính hình học và các lần kiểm thử phần mềm. Chưa có kết luận về độ chính xác hay tốc độ của mô hình cuối.

## Mục lục

1. [Xác định đầu vào, đầu ra và tiêu chí thành công](#bai-toan)
2. [Khảo sát dữ liệu và tìm đúng nhãn test](#khao-sat)
3. [Xác minh tọa độ bằng pixel và đổi sang YOLO](#toa-do)
4. [Phát hiện ảnh trùng và chia train, validation, test](#chia-tap)
5. [Xuất dataset, kiểm tra ngược và đọc biểu đồ](#kiem-tra)
6. [Xây dựng mô hình và xử lý biển nhỏ](#mo-hinh)
7. [Thiết kế huấn luyện và augmentation](#huan-luyen)
8. [Đóng gói, chạy Colab và phục hồi checkpoint](#colab)
9. [Đánh giá, chọn ngưỡng và phân tích lỗi](#danh-gia)
10. [Inference và chuẩn bị cho hai module kế tiếp](#inference)
11. [Những kiểm thử thực sự đã chạy](#kiem-thu)
12. [Cách tái lập và ghi nhận thí nghiệm tiếp theo](#tai-lap)

<a id="bai-toan"></a>
## 1. Xác định đầu vào, đầu ra và tiêu chí thành công

Tôi bắt đầu bằng việc đọc [README của dự án](../README.md), [detector CenterNet](../demo/detector.py), [luồng xử lý video](../demo/video.py) và [bộ chia dữ liệu cũ](../detection/src/preprocess.py). Dự án đã có CNN phân loại biển trên ảnh cắt và một detector trả về bốn nhóm. Với yêu cầu mới, phần YOLO nhận toàn cảnh và trả danh sách biển thuộc phạm vi 43 loại GTSRB.

```text
Ảnh hoặc frame BGR
    → YOLO11s
    → lọc theo confidence và loại khung chồng lặp bằng NMS
    → danh sách [x1, y1, x2, y2], confidence, class_id = 0
        ├── crop từ ảnh gốc → CNN nhận dạng sau này
        └── box + điểm theo từng frame → ByteTrack sau này
```

| Quyết định | Cách thực hiện | Hệ quả cần theo dõi |
|---|---|---|
| Học một lớp | Mọi ID GTSDB gốc từ 0 đến 42 thành `0 = traffic_sign` | Biển khác phạm vi vẫn có thể trông giống biển mục tiêu và gây báo nhầm |
| Ưu tiên tìm đủ biển | Đo recall chung và riêng với biển nhỏ, lưu ảnh bỏ sót | Hạ ngưỡng có thể tăng số box thừa, cần theo dõi cả precision và FP |
| Cần crop sát biển | Giữ tọa độ ảnh gốc, đo mAP50–95 và xem các box khớp chưa sát | Một dự đoán đạt IoU 0,50 vẫn có thể cắt mất một phần biển |
| Hướng tới video | Detector nhận mảng NumPy, đo thời gian từng frame với batch 1 | Tốc độ detector chưa bao gồm giải mã, vẽ, tracking hoặc CNN |
| Tách thí nghiệm | Dùng riêng thư mục `detection_yolo/`, cấu hình và split | Không so trực tiếp mAP của YOLO một lớp, validation 60 ảnh với CenterNet bốn nhóm, validation 120 ảnh |

**Điểm dễ nhầm khi tích hợp.** Trong YOLO mới, `class_id=0` chỉ có nghĩa là phát hiện một biển mục tiêu. Trong detector cũ, mã 0 là nhóm biển cấm. Trong nhãn gốc GTSRB, mã 0 lại là một loại biển cụ thể. Phải phân biệt ba hệ mã khi truyền dữ liệu giữa các module.

<a id="khao-sat"></a>
## 2. Khảo sát dữ liệu và tìm đúng nhãn test

### 2.1. Kiểm kê trước khi viết bộ chuyển đổi

Tôi đọc `ReadMe.txt`, `gt.txt` trong bộ gốc, sau đó đọc README, `datasetInfo.txt`, `GT_train.txt` và `GT_test.txt` của Extended GTSDB. Tôi đếm riêng ảnh trực tiếp trong thư mục và ảnh trong các thư mục lớp. Việc này phát hiện hai loại file PPM có vai trò khác nhau.

| Nguồn trong máy | Nội dung kiểm tra được | Cách dùng |
|---|---|---|
| `data_gtsdb/*.ppm` | 600 cảnh 1360 × 800, từ `00000` đến `00599` | Nguồn train và validation |
| `data_gtsdb/00/` đến `42/` | 853 ảnh cắt theo lớp | Đối chiếu pixel để xác minh tọa độ |
| `data_gtsdb/gt.txt` | 852 dòng, 506 cảnh có nhãn | Kiểm tra 600 ảnh đầu trong Full |
| `data_gtsdb/ex.txt` | Kết quả dự đoán ví dụ của cuộc thi | Loại khỏi nguồn ground truth |
| `Traffic-Sign-Recognition-master/Extended GTSDB/` | 1.814 dòng train, 841 dòng test, có mask semantic và instance | Chỉ hỗ trợ rà soát FP sau đánh giá |
| `../detection/data_gtsdb/` | Cả 600 cảnh giống từng byte với bản trong `detection_yolo/` | Không cộng thêm 600 ảnh vào tập học |

Nếu tìm đệ quy bằng `rglob("*.ppm")` trên bộ Train, ta sẽ thu được 1.453 đường dẫn. Trong số đó có các crop mang tên giống ảnh toàn cảnh. Script chỉ lấy file cấp gốc và kiểm tra đủ tên theo từng nguồn trước khi đọc.

### 2.2. Vì sao không dùng nhãn Extended để lấp phần test còn thiếu?

Hai bộ cùng có dòng dạng `tên_ảnh;trái;trên;phải;dưới;class_id` nhưng quy ước lớp khác nhau. Ví dụ thật ở cùng một vùng của ảnh đầu tiên.

```text
GTSDB gốc          00000.ppm;774;411;815;446;11
Extended GTSDB     00000.ppm;774;411;815;446;23
```

Extended còn gán nhãn bảng chỉ đường, biển phụ và nhiều đối tượng ngoài 43 loại. Tài liệu của bộ này liệt kê các ID 0–163 và mã 665 cho đối tượng chưa xác định. Trong dữ liệu khảo sát có 4 dòng mã 665 ở train và 6 dòng ở test. Lọc đơn thuần theo điều kiện `class_id <= 42` trên Extended sẽ chọn sai đối tượng.

Tôi giữ nguồn huấn luyện duy nhất là GTSDB gốc. `src/prepare_dataset.py` không đọc Extended. [src/review_fp.py](src/review_fp.py) chỉ dùng vị trí các vùng bổ sung để gợi ý kiểm tra sau khi đã có dự đoán.

### 2.3. Tìm đúng 300 ảnh và ground truth chính thức

Máy ban đầu chỉ có ảnh RGB của Train. Tôi tra [kho dữ liệu GTSDB của Đại học Copenhagen](https://erda.ku.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html) rồi kiểm tra nội dung thực tế thay vì quyết định theo tên file.

1. Tải file `gt.txt` rời. Bản nhận được có 852 dòng, bắt đầu bằng các box của ảnh `00000` thuộc train và kết thúc ở `00599`. Sau chuẩn hóa xuống dòng, nội dung khớp với train. Dù trang lưu trữ mô tả đây là nhãn test, tôi không dùng bản đó để ghép test.
2. Đọc mục lục ZIP Full bằng yêu cầu HTTP theo khoảng byte. Lấy `FullIJCNN2013/ReadMe.txt` và `FullIJCNN2013/gt.txt` cùng mã CRC32 các ảnh. Nhờ đó không phải tải lại toàn bộ 600 ảnh đã có.
3. Tải `TestIJCNN2013.zip`. Do đường tải đơn chậm, tôi tải theo các phần, ghép đúng thứ tự rồi kiểm tra CRC của các thành viên ZIP. Bản dùng local nằm ở `downloads/test.zip`.
4. Đối chiếu CRC32 theo từng tên. Cả 600 ảnh Train khớp với 600 ID đầu trong Full. Cả 300 ảnh Test khớp với 300 ID cuối trong Full khi cộng 600 vào số thứ tự.
5. Đối chiếu toàn bộ nhãn Train với phần tương ứng của Full bằng số lần xuất hiện từng dòng sau khi bỏ khoảng trắng thừa. File Full có 1.213 dòng, gồm 852 dòng của train và 361 dòng của test.

| Tên trong ZIP Test | ID dùng xuyên suốt project | Dùng ground truth của |
|---|---|---|
| `00000.ppm` | `00600` | `FullIJCNN2013/00600.ppm` |
| `00013.ppm` | `00613` | `FullIJCNN2013/00613.ppm` |
| `00299.ppm` | `00899` | `FullIJCNN2013/00899.ppm` |

**Vì sao cần kiểm tra nội dung ảnh?** Cả Test và Train đều có `00000.ppm`. Nếu ghép theo tên file trần, chương trình có thể chạy bình thường và vẫn đặt nhãn của cảnh khác lên ảnh. [src/scene_crc32.txt](src/scene_crc32.txt) lưu một mã CRC cho mỗi ID Full theo đúng thứ tự. Script còn dùng SHA-256 của các dòng nhãn Full đã chuẩn hóa và SHA-256 của pixel sau giải mã. Ba kiểm tra này lần lượt phát hiện sai file nguồn, sai bộ nhãn và trùng nội dung ảnh.

Cách lấy từng phần là thao tác chuẩn bị dữ liệu ban đầu. Khi tái lập trên máy mới, có thể đưa thẳng ZIP Full vào `--full` như mục 12. Không cần tự tính các khoảng byte.

<a id="toa-do"></a>
## 3. Xác minh tọa độ bằng pixel và đổi sang YOLO

Mã chính nằm trong [src/prepare_dataset.py](src/prepare_dataset.py), [src/utils.py](src/utils.py) và [tests/test_annotations.py](tests/test_annotations.py).

### 3.1. Chọn quy ước bằng cách đối chiếu crop

README gốc cho biết thứ tự bốn tọa độ. Để biết pixel đầu tiên được đánh số từ 0 hay 1 và biên cuối có được tính hay không, tôi cắt lại vùng biển theo ba cách. Với mỗi cách, tôi so sánh các byte pixel thu được với tập ảnh crop của chính lớp gốc đó.

| Cách cắt thử trong NumPy | Số dòng khớp trên 852 dòng train |
|---|---:|
| `image[top-1:bottom, left-1:right]` | **852** |
| `image[top:bottom, left:right]` | 0 |
| `image[top:bottom+1, left:right+1]` | 0 |

Kết quả xác nhận **tọa độ gốc bắt đầu từ 1 và tính cả hai biên**. Trong Python, pixel đầu tiên có chỉ số 0 và điểm dừng của lát cắt bị loại ra. Vì vậy cần trừ 1 ở trái và trên, giữ nguyên phải và dưới. Tôi dùng cùng quy ước cho toàn bộ nhãn Full. Phép kiểm chứng độc lập bằng crop đã thực hiện trên Train.

Ví dụ, một biển có tọa độ gốc `[1, 1, 1, 1]` chiếm đúng một pixel. Sau đổi được `[0, 0, 1, 1)`. Nếu chỉ lấy `right-left` ở hệ gốc, ta sẽ tính nhầm chiều rộng bằng 0.

### 3.2. Theo dấu ảnh thật 00000 qua từng bước

Dòng đầu trong `data_gtsdb/gt.txt` là `00000.ppm;774;411;815;446;11`. Ảnh có chiều rộng `W = 1360` và chiều cao `H = 800`.

| Đại lượng | Phép tính | Kết quả |
|---|---|---|
| Góc trên trái | (774 − 1, 411 − 1) | (773, 410) |
| Biên dưới phải mở | (815, 446) | (815, 446) |
| Rộng và cao | (815 − 773, 446 − 410) | 42 × 36 px |
| Tâm | ((773 + 815) / 2, (410 + 446) / 2) | (794, 428) |
| Tâm chuẩn hóa | (794 / 1360, 428 / 800) | (0,5838235294, 0,535) |
| Kích thước chuẩn hóa | (42 / 1360, 36 / 800) | (0,0308823529, 0,045) |

[File TXT thực tế của ảnh 00000](dataset/labels/train/00000.txt) chứa đúng một dòng.

```text
0 0.5838235294 0.5350000000 0.0308823529 0.0450000000
```

Số 0 đầu tiên là lớp đích. [Metadata](dataset/metadata/scenes.json) vẫn giữ `class_id=11` và `box=[773,410,815,446]`. Nhờ vậy có thể phân tích sau này xem detector hay bỏ sót loại biển gốc nào.

Các công thức trong `to_yolo()` và `from_yolo()` tạo thành một phép kiểm tra hai chiều.

```text
cx = (x1 + x2) / (2W)       cy = (y1 + y2) / (2H)
w  = (x2 - x1) / W          h  = (y2 - y1) / H

x1 = (cx - w/2) × W         y1 = (cy - h/2) × H
x2 = (cx + w/2) × W         y2 = (cy + h/2) × H
```

Đối chiếu crop và chuyển đổi ngược kiểm tra hai lỗi khác nhau. Nếu cả hàm chuyển xuôi và hàm chuyển ngược đều dùng cùng một quy ước sai, chúng vẫn có thể khôi phục nhau hoàn hảo. Ảnh crop của bộ dữ liệu cung cấp căn cứ độc lập để phát hiện sai lệch đó.

### 3.3. Xử lý nhãn lỗi, nhãn trùng và ảnh âm tính

- `parse_gt()` kiểm tra sáu trường, tên năm chữ số kèm đuôi PPM, giới hạn ID của nguồn và class 0–42. Box sau đổi phải thỏa `0 ≤ x1 < x2 ≤ W` và `0 ≤ y1 < y2 ≤ H`. Sai định dạng hay tọa độ sẽ báo dòng lỗi và dừng, không tự sửa box.
- Dòng 535 lặp lại `00340.ppm;827;543;851;567;14`. Tôi giữ một bản và ghi sự kiện vào [audit.json](dataset/metadata/audit.json). Ảnh 00340 vẫn còn hai biển hợp lệ, thuộc ID gốc 14 và 33. Nếu hai lớp khác nhau dùng đúng cùng một box, chương trình dừng để kiểm tra.
- Tôi duyệt danh sách ảnh đầy đủ thay vì chỉ duyệt tên xuất hiện trong nhãn. Ví dụ `00108` có ảnh và một TXT rỗng. Ảnh này giúp mô hình học cách giảm báo nhầm khi không có biển thuộc phạm vi mục tiêu.

Số box cuối cùng theo ID là `852 − 1 + 361 = 1.212`. Việc loại dòng trùng này diễn ra trước khi gộp 43 lớp và trước khi tính phân bố để chia tập.

<a id="chia-tap"></a>
## 4. Phát hiện ảnh trùng và chia train, validation, test

### 4.1. Phân biệt bản sao chính xác và cảnh tương tự

Ở lần chạy đầu tiên trên đủ 900 ID, kiểm tra yêu cầu 900 mã băm pixel khác nhau đã dừng chương trình. Tôi đối chiếu lại hai mục trong ZIP Test và phát hiện **00613 và 00881 có nội dung PPM giống từng byte**. Cả hai nằm trong test. Nhãn của chúng có một khác biệt nhỏ.

| ID | Box thứ nhất sau chuyển đổi | Box thứ hai |
|---|---|---|
| 00613 | `[1131, 560, 1169, 598]` | `[477, 545, 513, 581]` |
| 00881 | `[1130, 560, 1168, 598]` | `[477, 545, 513, 581]` |

Box thứ nhất lệch ngang 1 pixel. Hai mục tiêu giữ đủ 300 ID chính thức và chỉ đếm mỗi cảnh một lần sẽ cho hai mẫu số khác nhau. Tôi lưu cả hai cách đọc.

- **Báo cáo chính thức** giữ riêng từng nhãn và đủ 300 ID, 361 box. Khi tạo mới trên Linux, hai tên PNG dùng chung dữ liệu qua hard link. File ZIP giữ cả hai tên để giải nén được như một dataset thông thường.
- **Phân tích bổ sung** dùng [test_unique.txt](dataset/splits/test_unique.txt), giữ ID xuất hiện trước là 00613. Tập này có 299 cảnh và 359 box. Mã đánh giá dùng lại dự đoán để tính P/R/F1 và recall theo kích thước ở cùng ngưỡng. Không tính lại mAP riêng cho tập 299.
- `check_duplicates()` chỉ chấp nhận đúng cặp đã xác minh. Có 900 ID, 899 nội dung ảnh khác nhau và không có bản sao pixel nào xuất hiện ở hai split khác nhau.

### 4.2. Gom nhóm các cảnh có thể gần trùng

Chỉ 600 ảnh gốc của Train được đưa vào [src/split.py](src/split.py). Tôi tạo ảnh xám 68 × 40 bằng `INTER_AREA` để so sánh bố cục chung, giữ nguyên ảnh lớn để huấn luyện. Với mỗi ảnh xám, tôi trải phẳng thành vector, trừ trung bình và chuẩn hóa theo độ dài vector.

Tôi so sánh mọi cặp, kể cả các ID cách xa nhau. Hai ảnh được nối khi hệ số tương quan lớn hơn 0,94 và trung bình trị tuyệt đối của chênh lệch độ sáng không quá 12 trên thang 0–255. Nếu A nối B và B nối C thì cả ba cùng một nhóm.

| Cặp ID | Chênh lệch sáng trung bình | Split |
|---|---:|---|
| 00122 và 00558 | 11,949 | Train |
| 00439 và 00440 | 11,210 | Train |
| 00553 và 00581 | 11,235 | Train |

Đây là ba **cặp ứng viên** trong 597 nhóm. Chẳng hạn 00122 có hai biển và 00558 không có nhãn mục tiêu. Bố cục giống nhau không đủ để kết luận là cùng một khung hình. Vì vậy tôi giữ cả hai ảnh, chỉ ràng buộc chúng cùng split. Không có mã chuỗi video để chứng minh đã tìm được mọi cảnh liên tiếp.

### 4.3. Tìm validation đại diện cho 600 ảnh

Tôi dùng `numpy.random.default_rng(42)`, xáo trộn thứ tự nhóm 5.000 lần và lấy các nhóm nguyên vẹn đến khi đủ 60 ảnh. Mỗi phương án được chấm theo 50 đại lượng đếm.

1. Số ảnh âm tính, số ảnh có ít nhất một biển nhỏ và tổng số box.
2. Số box của từng nhóm gốc gồm cấm, cảnh báo, hiệu lệnh và khác.
3. Số box của từng ID gốc trong 43 lớp.

Với mỗi đại lượng, mục tiêu là 10% giá trị trên 600 ảnh. Sai lệch được tính bằng `(thực tế − mục tiêu)² / max(mục tiêu, 1)`. Điểm của cả phương án bằng tổng sai lệch của 7 đại lượng đầu cộng 0,03 lần tổng của 43 lớp. Tôi lấy phương án có điểm thấp nhất trong số đã thử. Hệ số 0,03 giúp 43 đại lượng chi tiết không lấn át các đặc điểm ưu tiên.

| Đặc điểm | Toàn bộ 600 ảnh | Mục tiêu 10% | Validation thực tế |
|---|---:|---:|---:|
| Ảnh âm tính | 94 | 9,4 | 9 |
| Ảnh có biển nhỏ | 183 | 18,3 | 18 |
| Tổng box | 851 | 85,1 | 87 |
| Biển cấm | 396 | 39,6 | 42 |
| Biển cảnh báo | 156 | 15,6 | 15 |
| Biển hiệu lệnh | 114 | 11,4 | 11 |
| Biển khác | 185 | 18,5 | 19 |

Train có đủ 43 ID gốc. Validation chỉ có 26 ID gốc và 23 box nhỏ. **Một biển nhỏ được tìm thấy thêm hoặc bị bỏ sót sẽ làm recall nhóm nhỏ thay đổi khoảng 4,35 điểm phần trăm** vì mẫu số là 23. Khi so sánh hai thí nghiệm, cần báo cả số biển tìm được và xem lại đúng các ảnh có thay đổi.

Các danh sách [train](dataset/splits/train.txt), [validation](dataset/splits/val.txt) và [test](dataset/splits/test.txt) là căn cứ tái lập. Khi so sánh 960 với 1280, dùng nguyên cùng một bản dataset đã đóng gói.

<a id="kiem-tra"></a>
## 5. Xuất dataset, kiểm tra ngược và đọc biểu đồ

### 5.1. Từ PPM sang PNG

`convert_one()` kiểm tra CRC, giải mã và yêu cầu ảnh ba kênh uint8 cao 800, rộng 1360. `save_one()` ghi PNG lossless với mức nén 2. Mức nén ảnh hưởng thời gian ghi và dung lượng. Pixel được đối chiếu lại sau giải mã. OpenCV giữ thứ tự kênh BGR nhất quán khi tính SHA-256 ở cả hai đầu.

```text
dataset/
├── images/{train,val,test}/NNNNN.png
├── labels/{train,val,test}/NNNNN.txt
├── data.yaml
├── splits/{train,val,test,test_unique}.txt
└── metadata/{scenes,audit}.json
```

[data.yaml](dataset/data.yaml) dùng đường dẫn tương đối và một lớp duy nhất. Mỗi ảnh có đúng một file nhãn cùng tên gốc.

```yaml
train: images/train
val: images/val
test: images/test
names:
  0: traffic_sign
```

Khi chạy lại, tên file được quyết định bởi ID và split. PNG có pixel đúng được giữ lại, TXT được tạo lại từ đầu để tránh ghi nối. Nếu có file ngoài danh sách dự kiến trong thư mục ảnh hoặc nhãn, chương trình dừng và chỉ ra vị trí. Có thể dùng `--output` để tạo một bản riêng.

### 5.2. Ba lớp kiểm tra độc lập

| Bước kiểm tra | Câu hỏi cần trả lời | Kết quả |
|---|---|---|
| Đối chiếu với crop do bộ dữ liệu cung cấp | Hiểu đúng tọa độ gốc chưa? | Khớp toàn bộ 852 dòng train trước lọc |
| Đọc lại bằng [src/validate.py](src/validate.py) | PNG có đổi pixel, TXT có lệch tọa độ, split có sai ID không? | Đủ 900 ảnh và 1.212 box. Sai số tọa độ cực đại 9,6 × 10⁻⁸ px, dưới ngưỡng 10⁻⁵ px |
| Vẽ từ TXT bằng [src/visualize.py](src/visualize.py) | Box có bao đúng biển khi xem trên toàn cảnh không? | Đã sinh và xem hai bảng tổng hợp gồm 24 ảnh |

Bộ trực quan chọn hai ảnh cho mỗi tình huống ở mỗi tập train và validation, không dùng lại một ID trong cùng bảng. Sáu tình huống là biển nhỏ, nhiều biển, ảnh âm tính, biển gần biên, cảnh tối và cảnh sáng. Khi vẽ bằng OpenCV, góc cuối là `(x2−1, y2−1)` để khớp quy ước biên mở.

![Mười hai ảnh validation có box vàng được giải mã từ file YOLO](reports/val_preview.jpg)

Có thể mở [bảng train](reports/train_preview.jpg) và [các PNG độ phân giải gốc](reports/samples/) để phóng to. Ở ảnh âm tính, không có khung vàng là kết quả dự kiến. Khung vàng biểu diễn nhãn thật, chưa phải dự đoán của YOLO.

### 5.3. Kết quả thống kê

[src/analyze_dataset.py](src/analyze_dataset.py) tính diện tích trên ảnh gốc. Quy ước dùng trong project là nhỏ khi diện tích dưới 32² px, vừa từ 32² đến dưới 96² px và lớn từ 96² px. Vì phân nhóm bằng diện tích, không cần cả chiều rộng lẫn chiều cao đều nhỏ hơn 32.

| Tập | Ảnh | Ảnh âm tính | Box | Nhỏ | Vừa | Lớn | Ảnh có biển nhỏ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 540 | 85 | 764 | 269 | 465 | 30 | 165 |
| Validation | 60 | 9 | 87 | 23 | 59 | 5 | 18 |
| Test chính thức | 300 | 65 | 361 | 104 | 247 | 10 | 81 |
| Tổng theo ID | 900 | 159 | 1.212 | 396 | 771 | 45 | 264 |

![Phân bố lớp gốc, chiều rộng, chiều cao, tỷ lệ diện tích và số biển trên 600 ảnh phát triển](reports/distribution.png)

Biểu đồ chỉ dùng 600 ảnh train và validation. Trong 851 box thuộc phần này, 292 box nhỏ, tương đương 34,31%. Riêng tập train có diện tích box trung vị 1.444 px², khoảng 0,133% diện tích toàn cảnh. Một ảnh train có thể chứa tới 6 biển. Các giá trị theo lớp, phân vị và tần suất đầy đủ nằm trong [statistics.json](reports/statistics.json).

Tôi thống kê test để kiểm tra tính đầy đủ. Dữ liệu dùng để chọn hướng thử nghiệm và chia validation chỉ đến từ 600 ảnh phát triển.

<a id="mo-hinh"></a>
## 6. Xây dựng mô hình và xử lý biển nhỏ

### 6.1. Từ yêu cầu đến kiến trúc thực thi

Theo yêu cầu, tôi dùng **YOLO11s pretrained** qua Ultralytics và giữ kiến trúc chuẩn. Công việc xây dựng mô hình ở đây gồm chuẩn hóa dữ liệu một lớp, nạp trọng số, cấu hình quá trình học, quản lý checkpoint, viết bộ đánh giá và giao diện dự đoán. Các lớp mạng và vòng lặp lan truyền ngược do Ultralytics và PyTorch thực hiện.

Tôi đối chiếu cấu hình `ultralytics/cfg/models/11/yolo11.yaml` trong môi trường 8.4.40 với log mô hình đã khởi tạo. Có thể đọc mạng theo ba đoạn.

| Thành phần | Cấu trúc quan sát được | Vai trò |
|---|---|---|
| Backbone | Conv, C3k2, SPPF, C2PSA | Trích đặc trưng hình ảnh ở nhiều mức chi tiết và ngữ cảnh |
| Ghép đặc trưng | Upsample, Concat, C3k2 và các lớp giảm kích thước | Kết hợp tín hiệu vị trí ở mức chi tiết với thông tin ngữ cảnh ở mức thô |
| Đầu Detect | Nhận ba mức P3, P4, P5 có stride 8, 16, 32 | Dự đoán vị trí và điểm lớp trên nhiều thang kích thước |

Ở lần smoke test CPU, log ghi nhận `nc=80` được thay bằng `nc=1`. Ultralytics chuyển được **493/499 mục trọng số** khớp từ checkpoint pretrained. Mạng một lớp lúc khởi tạo huấn luyện có **9.428.179 tham số**. 493/499 là số mục trạng thái khớp khi nạp, không phải số lớp mạng hay độ chính xác.

### 6.2. Vì sao chọn thử 960 và 1280?

Mở [ảnh train 00536](reports/samples/train_small_00536.png). Trong ba biển của ảnh này có box `[723, 478, 740, 495]` thuộc class gốc 38. Kích thước 17 × 17 px chỉ chiếm khoảng 0,0266% diện tích ảnh.

Để ước lượng kích thước khi thu ảnh giữ tỷ lệ, tôi lấy chiều rộng gốc nhân với `imgsz / 1360`. Bảng này bỏ qua làm tròn, padding và biến đổi ngẫu nhiên khi train.

| Cạnh dài đầu vào | Tỷ lệ so với ảnh gốc | Chiều rộng biển 17 px | Chiều rộng trên P3, stride 8 |
|---|---:|---:|---:|
| 960 | 0,706 | 12 px | khoảng 1,5 bước lưới |
| 1280 | 0,941 | 16 px | khoảng 2 bước lưới |

Bốn pixel thêm có thể giúp giữ đường viền biển. Đổi lại, diện tích đầu vào vuông ở 1280 lớn gấp khoảng 1,78 lần 960. Đó là tỷ lệ số pixel, không phải dự đoán GPU sẽ chậm chính xác 1,78 lần. Cần đo recall biển nhỏ, mAP50–95, VRAM và latency trên cùng phần cứng. Hai cấu hình hiện cũng thay đổi batch nên không thể quy toàn bộ chênh lệch cho độ phân giải.

### 6.3. Mô hình học gì khi chỉ có một lớp?

Dù đầu ra chỉ có `traffic_sign`, mô hình vẫn phải xác định vị trí nào có biển và vị trí nào thuộc nền. Trong log train có ba thành phần loss. Các hệ số sau là mặc định của bản 8.4.40 đã kiểm tra tại `ultralytics/cfg/default.yaml` và `ultralytics/utils/loss.py`, không phải kết quả dò tham số.

| Thành phần | Hệ số | Ý nghĩa khi theo dõi huấn luyện |
|---|---:|---|
| `box_loss` | 7,5 | Phạt sai khác hình học giữa box dự đoán và mục tiêu, sử dụng CIoU |
| `cls_loss` | 0,5 | So sánh điểm lớp tại các vị trí dự đoán với mục tiêu được gán bằng BCE với logits |
| `dfl_loss` | 1,5 | Distribution Focal Loss giúp học phân bố khoảng cách đến bốn cạnh của box |

Khi xem `results.csv`, cần đọc cả loss train lẫn validation, rồi kiểm tra trực tiếp recall và chất lượng box. Nếu loss train tiếp tục giảm trong khi mAP validation không tăng, nên xem lại các ca bỏ sót và dấu hiệu học quá khớp trước khi tăng số epoch.

<a id="huan-luyen"></a>
## 7. Thiết kế huấn luyện và augmentation

### 7.1. Các cấu hình đầu tiên

[configs/train.yaml](configs/train.yaml) là baseline. [configs/train_1280.yaml](configs/train_1280.yaml) chỉ đổi `imgsz` từ 960 lên 1280 và `batch` từ 8 xuống 4. Cả hai đều là giả thuyết cần kiểm tra trên validation.

| Tham số | Giá trị ban đầu | Ý nghĩa |
|---|---|---|
| `model`, `pretrained` | `yolo11s.pt`, true | Khởi tạo từ trọng số có sẵn, sau đó fine-tune trên 540 ảnh |
| `epochs`, `patience` | 150, 30 | 150 là trần. Cho phép dừng sớm khi fitness không cải thiện |
| `optimizer` | auto | Ultralytics chọn optimizer và các tham số liên quan. Ghi lại lựa chọn thật từ log mỗi lần chạy |
| `device`, `workers`, `amp` | 0, 2, true | Dùng GPU đầu tiên trên Colab, hai worker đọc dữ liệu và hỗ trợ tính toán hỗn hợp |
| `seed`, `deterministic` | 42, true | Hạn chế biến thiên giữa các lần chạy. Lưu thêm phiên bản thư viện và GPU |
| `save`, `save_period` | true, 10 | Lưu checkpoint từng epoch và giữ các mốc định kỳ |
| `val`, `plots` | true, true | Đánh giá validation và sinh biểu đồ |

[src/train.py](src/train.py) đọc YAML, lấy tên trọng số và chuyển ba khóa bổ sung về tương phản, độ sáng và xác suất thành `A.RandomBrightnessContrast`. Phần tham số còn lại cùng transform được kiểm tra bằng `get_cfg(overrides=args)`. Cách này tránh truyền một khóa riêng của project vào API Ultralytics chưa hỗ trợ khóa đó.

Trong lần chạy ngắn trên CPU, `auto` chọn AdamW với learning rate ban đầu 0,002. Đây là quan sát ở bài thử ít batch. Lần train đủ dữ liệu có thể chọn khác.

### 7.2. Thiết kế biến đổi cho biển nhỏ

| Nhóm | Cấu hình trong YAML | Lý do và rủi ro cần quan sát |
|---|---|---|
| Màu | `hsv_h=0.01`, `hsv_s=0.25`, `hsv_v=0.20` | Mô phỏng khác biệt ánh sáng và độ bão hòa, hạn chế đổi sắc quá mạnh |
| Sáng và tương phản | Giới hạn sáng 0,06 và tương phản 0,12, xác suất 0,30 | Cho phép mô hình gặp ảnh nhạt hoặc tối hơn. Cần xem ảnh train thực vì HSV cũng thay đổi độ sáng |
| Hình học | Xoay tối đa 4°, dịch 0,06, scale 0,20 | Thay đổi vị trí và kích thước nhẹ, giảm nguy cơ làm mất chi tiết ở biển nhỏ |
| Mosaic | Xác suất 0,35, tắt trong 15 epoch cuối của lịch 150 | Tăng số bối cảnh trong một ảnh. Biển có thể bị thu nhỏ hoặc cắt ở mép nên chỉ dùng một phần số mẫu |
| Lật và biến dạng | Hai hướng flip, shear, perspective đều bằng 0 | Giữ hướng mũi tên, mặt chữ và hình dáng gần dữ liệu đường phố |
| Trộn ảnh | MixUp, CutMix, Copy-Paste đều bằng 0 | Giữ baseline dễ phân tích trước khi thử thêm biến đổi |

Tôi để các biến đổi ngẫu nhiên trong bộ nạp train. PNG và TXT trên đĩa giữ nguyên. Validation và test vẫn cần resize và padding theo đầu vào mạng, nhưng không áp dụng augmentation ngẫu nhiên.

**Nếu GPU thiếu bộ nhớ**, giảm batch theo thứ tự 8 → 4 → 2 → 1 trước khi giảm độ phân giải. Khi đổi kích thước đầu vào, đặt tên thí nghiệm mới. Nếu muốn tách riêng tác động của độ phân giải, có thể so sánh bổ sung 960 và 1280 với cùng batch 4 khi đủ tài nguyên.

<a id="colab"></a>
## 8. Đóng gói, chạy Colab và phục hồi checkpoint

### 8.1. Tách môi trường local và Colab

Máy local dùng Python 3.12.11 trong `.venv` riêng, torch 2.10.0+cpu, torchvision 0.25.0+cpu và Ultralytics 8.4.40. Tôi dùng CPU cho tiền xử lý, test và kiểm tra cơ chế học. Colab giữ cặp torch và torchvision có CUDA sẵn trong runtime.

Trong lần cài đầu, trình giải phụ thuộc tìm torch trên PyPI trước và không thấy bản có hậu tố `+cpu`. Tôi đặt kho PyTorch CPU ở vị trí ưu tiên. Hai gói OpenCV do Ultralytics và Albumentations kéo theo ban đầu có phiên bản khác nhau. Tôi cố định cả hai về 4.12.0.88 trong [requirements.txt](requirements.txt), kiểm tra lại bằng `uv pip check` và thử import.

[scripts/package_colab.py](scripts/package_colab.py) xác thực dataset trước khi nén. Tôi dùng danh sách file cho phép để tránh đóng gói môi trường ảo, PPM gốc, Extended, cache, log và trọng số. PNG đã nén nên được lưu trực tiếp trong ZIP. Các file văn bản được nén. Script kiểm tra CRC các thành viên và ghi SHA-256 cho hai ZIP.

| File đã tạo | Nội dung | Kết quả kiểm tra tại lần đóng gói |
|---|---|---:|
| [project.zip](dist/project.zip) | Mã Python, cấu hình, notebook, tests, yêu cầu thư viện, README và danh sách CRC | 22 file, 43.998 byte |
| [dataset.zip](dist/dataset.zip) | 900 PNG, 900 TXT, 4 danh sách ID, 2 metadata JSON và 1 YAML | 1.807 file, 1.365.878.019 byte |
| [SHA256SUMS](dist/SHA256SUMS) | Hai mã băm để phát hiện sai phiên bản hoặc tải thiếu | Cả hai ZIP đều khớp |

### 8.2. Cách đọc notebook 23 cell

[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) có 10 phần. Bảng đếm từ cell 1, tính cả Markdown. Cell đầu là lời giới thiệu.

| Cell | Thao tác | Điểm nên kiểm tra |
|---|---|---|
| 2–3 | Đặt đường dẫn, tên model, kích thước, batch, epoch, tên run và các cờ | `RUN_TEST=False` khi còn thử nghiệm |
| 4–5 | Kiểm tra GPU, CUDA, VRAM, SSD và `nvidia-smi` | Dừng nếu runtime chưa cấp GPU |
| 6–8 | Mount Drive, copy ZIP, kiểm tra SHA nếu có, giải nén | Mã và dataset nằm trong hai thư mục riêng ở `/content` |
| 9–11 | Cài thư viện, import module, đọc YAML | Đúng Ultralytics 8.4.40 và cấu hình mong muốn |
| 12–13 | Kiểm tra dataset và vẽ mẫu | Ultralytics resolve đúng ba split, chỉ hiển thị train và validation |
| 14–15 | Nạp pretrained khi chạy mới, có thể bật smoke | Smoke dùng thư mục và model riêng |
| 16–17 | Train, resume hoặc tải run hoàn tất | Thư mục run và epoch khớp lịch sử |
| 18–19 | Đánh giá validation và đồng bộ báo cáo | Kiểm tra `threshold.json`, loss và mAP |
| 20–21 | Đánh giá chính thức khi bật `RUN_TEST` | Tái sử dụng ngưỡng từ validation |
| 22–23 | Dự đoán một ảnh validation có biển, xuất crop và kết quả | Mở ảnh minh họa trên Drive và tải trọng số |

Drive giữ dữ liệu lâu dài. Quá trình nạp ảnh nhiều lần khi train chạy trên SSD của Colab. Điều này cũng cho phép khởi động lại từ hai archive ban đầu khi runtime bị mất.

### 8.3. Điều gì xảy ra sau mỗi epoch?

[src/checkpoint.py](src/checkpoint.py) đăng ký ba callback thông qua [src/train.py](src/train.py). Tài liệu [callback của Ultralytics](https://docs.ultralytics.com/usage/callbacks/) mô tả vị trí các sự kiện trong quá trình học.

1. **`on_train_start`** kiểm tra thư mục đầu ra và epoch bắt đầu. Nếu resume, kiểm tra vị trí scheduler và phục hồi mốc tốt nhất cho early stopping. Gửi `args.yaml` lên nơi sao lưu.
2. **`on_model_save`** chạy sau khi trainer ghi checkpoint local. Sao lưu `last.pt` mỗi epoch. Khi fitness hiện tại bằng mức tốt nhất đã ghi nhận, đồng bộ cả `best.pt`. Cập nhật `results.csv` và `progress.json`. Mỗi 10 epoch hoàn tất, ghi thêm `periodic_0010.pt`, `periodic_0020.pt` và các mốc tiếp theo, chỉ giữ hai mốc gần nhất trên Drive.
3. **`on_train_end`** đồng bộ trọng số cuối sau bước loại optimizer, chuyển ảnh biểu đồ sang `plots/` và ghi `completed.json`. Lần đánh giá riêng lưu báo cáo vào `metrics/`.

Trong bản đã cài, `Metric.fitness()` của detection gán trọng số 1 cho mAP50–95 và 0 cho ba giá trị P, R, mAP50 còn lại. Vì vậy **epoch tạo ra best.pt được chọn theo mAP50–95 validation**. Confidence dùng trong inference sẽ được chọn sau, theo F1 trên validation. Đây là hai quyết định riêng.

Quy trình ghi của `copy_checked()` là sao chép sang file tạm cùng thư mục đích, so SHA-256 với nguồn, sao lưu đích cũ dưới tên `*.backup.pt` khi cần, rồi mới gọi `os.replace`. Nếu copy thất bại, hàm báo lỗi trước khi thay thế đích. Google Drive có độ trễ đồng bộ, nên phép thử trên filesystem local chưa đủ để cam kết mọi lần ghi đều đã lên máy chủ.

### 8.4. Resume thật sau khi mất runtime

Giả sử epoch 37 đã được đồng bộ và phiên bị ngắt giữa epoch 38. Đây là ví dụ minh họa cách đếm epoch. Người dùng giữ `EPOCHS=150`, cùng tên run và đường dẫn, bật `RESUME=True`. Checkpoint lưu chỉ số epoch từ 0, nên chỉ số 36 ứng với 37 epoch đã xong. Lần tiếp theo bắt đầu lại từ đầu epoch 38.

```text
Khôi phục hai ZIP về SSD
    → kiểm tra experiment.json, cấu hình, fingerprint dữ liệu và completed.json
    → mở last.pt, kiểm tra epoch, optimizer, tên run và đường dẫn
    → đối chiếu best.pt và dựng results.csv từ lịch sử trong checkpoint
    → nạp YOLO(last.pt), gọi train(resume=True, ...)
    → kiểm tra epoch khởi đầu và scheduler trước khi học tiếp
```

- Ultralytics nạp optimizer, bộ chia tỷ lệ gradient của AMP và EMA nếu có. EMA là bản trung bình trượt của trọng số mô hình. Scheduler được dựng lại từ lịch học và đặt về vị trí tương ứng epoch, theo cách triển khai của phiên bản đã chọn.
- Nếu mất kết nối sau khi sao lưu last nhưng trước khi sao lưu best, hàm `restore()` có thể lấy last làm best khi fitness trong last đúng bằng best fitness.
- Nếu CSV trên Drive chưa đồng bộ xong, script lấy lịch sử `train_results` trong checkpoint để dựng CSV đến đúng epoch. Nếu số dòng không khớp, nó dừng.
- Thiếu hoặc hỏng checkpoint, run đã hoàn tất, khác tên hoặc dữ liệu đều gây lỗi rõ ràng. Khi khôi phục thủ công, nên giữ một bản sao thư mục run trước khi phục hồi `last.backup.pt` và nếu cần cả `best.backup.pt` tương ứng. Chỉ mở checkpoint từ nguồn tin cậy.
- Nếu ngắt trước lần lưu đầu tiên, chưa có trạng thái cho resume. Nếu run đã hoàn tất và bị loại optimizer, chuyển sang chế độ đánh giá. Việc resume ở ranh giới epoch không đảm bảo tái tạo từng batch ngẫu nhiên giống hệt phiên chạy liên tục.

<a id="danh-gia"></a>
## 9. Đánh giá, chọn ngưỡng và phân tích lỗi

### 9.1. Tách các ngưỡng có chức năng khác nhau

[src/evaluate.py](src/evaluate.py) dùng `best.pt`. Nó gọi `model.val()` để tính mAP, sau đó chạy dự đoán từng ảnh để phân tích ở một ngưỡng cố định.

| Giá trị | Câu hỏi đang giải quyết |
|---|---|
| Confidence sàn 0,001 | Cần giữ các dự đoán điểm thấp đến đâu để dựng đường cong và quét ngưỡng? |
| IoU NMS 0,60 | Hai dự đoán của cùng lớp có chồng nhau đủ nhiều để loại bớt khung lặp không? |
| IoU ghép GT 0,50 | Dự đoán có khớp một biển thật chưa được dùng để tính TP không? |
| Confidence vận hành | Sau khi chọn trên validation, dự đoán nào được giữ khi chạy detector? |

IoU bằng diện tích giao chia diện tích hợp của hai box. Để tính P/R/F1 ở một ngưỡng, với mỗi ảnh, tôi sắp dự đoán theo confidence giảm dần. Mỗi dự đoán lấy GT còn trống có IoU cao nhất nếu IoU đạt 0,50. Một GT chỉ được ghép một lần. GT còn lại là FN, dự đoán không ghép được là FP.

Bài kiểm thử `test_one_to_one_and_threshold` minh họa trường hợp có hai GT và ba dự đoán. Hai dự đoán điểm 0,8 và 0,4 cùng bám vào biển thứ nhất. Dự đoán điểm 0,6 bám biển thứ hai. Tại ngưỡng 0,25, có 2 TP và 1 FP lặp. Tại ngưỡng 0,60, dự đoán lặp bị loại. Đây là dữ liệu kiểm thử có chủ đích, không phải kết quả thực nghiệm GTSDB.

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2TP / (2TP + FP + FN)
Recall nhỏ = số GT nhỏ được ghép / tổng số GT nhỏ
```

Ngưỡng được quét tại 0,001 và từ 0,01 đến 0,99 với bước 0,01. Thứ tự ưu tiên là F1 cao hơn, recall cao hơn, ít FP hơn rồi ngưỡng cao hơn. Quy tắc này hướng tới cân bằng giữa báo nhầm và bỏ sót. Nó không áp đặt mức recall tối thiểu.

`threshold.json` lưu ngưỡng cùng mã SHA của trọng số, SHA metadata, kích thước ảnh, IoU NMS và IoU ghép. Khi chạy test, script kiểm tra các giá trị này trùng với lần đánh giá validation. Trong notebook, chạy lại toàn bộ từ đầu sẽ tính lại bước validation trước khi đến cell test. Không quét confidence trên test.

### 9.2. Đọc kết quả khi đã train xong

| File hoặc thư mục trong `metrics/val/` | Nội dung cần xem |
|---|---|
| `training_history.png` | Ba cặp loss train/validation và hai đường mAP theo epoch |
| `ultralytics/` | PR, F1-confidence và confusion matrix do thư viện tạo |
| `threshold_sweep.json`, `threshold.json` | Bảng quét trên validation và ngưỡng được chọn |
| `metrics.json` | TP, FP, FN, P/R/F1, mAP50, mAP50–95, thống kê từng cỡ và tốc độ |
| `confusion_fixed.png` | Ma trận tại ngưỡng vận hành. Ô true negative để trống vì không có tập hữu hạn duy nhất các box nền |
| `matches.json`, `examples/` | Chi tiết từng ảnh và tối đa 8 ví dụ cho mỗi nhóm thực sự xuất hiện |
| `fp_candidates.csv`, `review.json` | Danh sách FP và kết quả rà soát bổ sung sau khi chạy `src.review_fp` |

Với một lớp, mAP50 là AP của `traffic_sign` tại IoU 0,50. mAP50–95 còn lấy trung bình trên 10 ngưỡng IoU cách nhau 0,05. Nếu mAP50 tốt nhưng mAP50–95 thấp hơn đáng kể, hãy kiểm tra vị trí các cạnh và chất lượng crop trước khi kết luận nguyên nhân.

### 9.3. Quy trình xem lỗi

1. Mở nhóm `small_fn` trước. Đối chiếu kích thước biển thật, tình trạng mờ và độ tương phản. Kiểm tra cùng ID ở cả hai lần train 960 và 1280.
2. Với FP, xem `duplicate` khi một GT đã có dự đoán tốt hơn. Nhóm `localization` có IoU tốt nhất từ 0,10 đến dưới 0,50. Các trường hợp còn lại vào `review`.
3. Mở những TP có IoU từ 0,50 đến dưới 0,75. Chúng đạt tiêu chí phát hiện nhưng có thể cắt thiếu chữ hoặc lấy quá nhiều nền.
4. Trên ảnh minh họa, GT màu xanh lam, TP xanh lá, FP đỏ và FN cam. Xem thêm `matches.json` để đối chiếu tọa độ khi các khung chồng nhau.
5. Điền `manual_label` trong `fp_candidates.csv` sau khi xem ảnh. Nếu Extended có sẵn, chạy `python -m src.review_fp <thư_mục_metrics>`. Công cụ gợi ý những FP có IoU ít nhất 0,50 với vùng Extended bổ sung sau khi loại vùng trùng GT gốc. Cần kiểm tra trực quan trước khi ghi nhận một biển ngoài 43 loại. Việc rà soát không thay đổi nhãn hay metric gốc.

Tốc độ được đo sau một lần làm nóng, batch 1. `forward_ms` do thư viện ghi cho phần suy luận mạng. `latency_ms` đo toàn bộ lời gọi `detect()` trên frame đã đọc vào RAM. `fps = 1000 / latency_ms`. Ở bước đánh giá, phép đo dùng confidence sàn 0,001. Thời gian đọc ảnh, giải mã video, vẽ, nhận dạng và tracking nằm ngoài phép đo này.

<a id="inference"></a>
## 10. Inference và chuẩn bị cho hai module kế tiếp

[src/detect.py](src/detect.py) kiểm tra loại tác vụ và tên lớp khi nạp model. Trọng số pretrained `yolo11s.pt` chưa được fine-tune vẫn có 80 lớp nên không thể dùng thay `best.pt` một lớp trong giao diện này.

Ví dụ dưới đây dành cho thời điểm đã tải thư mục run từ Drive về local. Tôi đọc ngưỡng trực tiếp từ báo cáo để tránh vô tình dùng giá trị mặc định 0,25.

```python
import json
from pathlib import Path

import cv2
from src.detect import TrafficSignDetector

run = Path("runs/yolo11s_960_seed42")
policy = json.loads((run / "metrics/val/threshold.json").read_text())
detector = TrafficSignDetector(
    weights=run / "weights/best.pt",
    conf_threshold=policy["conf"],
    imgsz=policy["imgsz"],
    iou=policy["nms_iou"],
    device="cpu",
)

frame = cv2.imread("dataset/images/val/00507.png")
detections = detector.detect(frame)
crops = list(detector.crops(frame, detections, padding=0.10))
overlay = detector.draw(frame, detections)
```

Mỗi phần tử trả về có `bbox` gồm bốn số thực theo pixel của frame gốc, `confidence` là số thực và `class_id=0`. Danh sách rỗng hợp lệ khi không phát hiện biển. Đối với video, chỉ khởi tạo detector một lần rồi gọi lại trên từng frame.

- **Dành cho CNN.** Hàm crop nới mỗi cạnh theo tỷ lệ kích thước box, làm tròn ra ngoài và giới hạn trong ảnh. Crop là bản sao từ frame gốc nên không dính đường viền và chữ đã vẽ. Frame từ OpenCV là BGR. Khi dùng CNN hiện có nhận RGB, cần chuyển kênh trước khi đưa vào bộ phân loại. Padding 10% ở ví dụ là tham số minh họa.
- **Dành cho tracking.** Bảo toàn tọa độ và điểm theo từng frame. Khi ghép ByteTrack sau này, cần kiểm tra ngưỡng đầu vào để detector không lọc mất các box điểm thấp mà tracker cần. Chưa có ID theo thời gian ở giai đoạn này.
- **Kết quả ghi ra đĩa.** Một ảnh hoặc thư mục ảnh tạo PNG và `detections.json`. Video tạo `detected.mp4` không âm thanh cùng `detections.jsonl`, một dòng mỗi frame. Kích thước lẻ được đệm ở cạnh phải hoặc dưới khi mã hóa. FPS xuất cố định theo nguồn, dùng 25 nếu không đọc được FPS.

<a id="kiem-thu"></a>
## 11. Những kiểm thử thực sự đã chạy

### 11.1. Kiểm thử tự động trên máy local

| Bộ kiểm thử | Số test | Nội dung |
|---|---:|---|
| [test_annotations.py](tests/test_annotations.py) | 7 | Biên ảnh, box một pixel, chuyển đổi hai chiều, nhãn lỗi, sai ID hoặc phạm vi, nhãn trùng hoặc mâu thuẫn, đối chiếu crop thật |
| [test_dataset.py](tests/test_dataset.py) | 4 | Tính tái lập của split, nhóm gần trùng, tham số YOLO, cấu trúc notebook và dataset thật |
| [test_pipeline.py](tests/test_pipeline.py) | 5 | Ghép 1-1, chọn ngưỡng, crop sát biên, chặn test khi chưa có ngưỡng, checkpoint hỏng và lỗi copy |

**Lần chạy cuối đạt 16/16, không bỏ qua test nào.** Trước khi có dataset hoàn chỉnh, kiểm thử dữ liệu thật đã tạm bỏ qua. Tôi chạy lại sau khi xử lý cặp ảnh test giống nhau và tạo đủ 900 ID. Việc chạy preprocessing lần hai giữ nguyên SHA-256 của hai file metadata và bốn danh sách ID.

### 11.2. Kiểm thử tích hợp

| Việc đã chạy | Cách kiểm tra và kết quả |
|---|---|
| Kiểm tra phụ thuộc, mã nguồn | `uv pip check`, `compileall`, `ruff check` và `ruff format --check` đều đạt ở lần kiểm tra cuối |
| Smoke train | YOLO11s pretrained thực hiện một epoch trên CPU với 8 ảnh train, 4 ảnh validation, `imgsz=320`, batch 2 và workers 0 |
| Mất phiên mô phỏng | Đặt tổng 2 epoch. Sau khi sao lưu epoch 1, phát tín hiệu ngắt và đổi tên thư mục run local để mô phỏng SSD trống. Khôi phục vào đúng đường dẫn, học tiếp epoch 2 và kiểm tra CSV có đúng hai dòng epoch 1 và 2 |
| Xác minh optimizer | Log ghi `Resume epoch 2, optimizer states=255`. Đây là số mục trạng thái optimizer, không phải số epoch |
| Chặn resume sai | Thử mở checkpoint hỏng, thiếu hoặc bị loại optimizer. Trong lần chạy thử riêng, yêu cầu resume run đã hoàn tất bị từ chối |
| Đánh giá trên tập nhỏ | Đã chạy đánh giá bằng checkpoint thử trên 2 ảnh validation tạm để kiểm tra luồng tính metric, xuất JSON và vẽ biểu đồ. Không dùng các con số này để mô tả chất lượng baseline |
| Inference | Đã chạy một ảnh, thư mục và clip thử 3 frame. Video xuất đọc lại được 3 frame và JSONL có 3 dòng |
| Notebook và ZIP | Đã kiểm tra định dạng notebook và biên dịch các cell code. Giải nén hai ZIP trong thư mục tạm, chạy Python cô lập với môi trường đã cài, import mã từ bản giải nén, kiểm tra 900 ảnh, hai bảng mẫu và nạp pretrained |

Khi thử giải nén local, tôi thay đường dẫn `/content` bằng thư mục tạm và dùng PIL để kiểm tra ảnh thay cho phần hiển thị IPython. Tôi bỏ qua bước cấp GPU, mount Drive và cài lại gói của Colab. Như vậy đã kiểm tra được tính di động của source và dataset, còn việc chạy liên tục trên Colab mới cần được xác minh thực tế.

### 11.3. Giới hạn của kết quả hiện có

- Chưa có run chính thức 960 hay 1280, chưa có `best.pt` dùng cho báo cáo. File `yolo11s.pt` ở thư mục gốc module là pretrained ban đầu.
- Chưa có số đo GPU, VRAM tối đa, độ trễ đồng bộ Drive hoặc thời gian khôi phục sau khi Colab thực sự ngắt.
- Đã đọc ảnh và nhãn test để kiểm tra dữ liệu. Chưa chạy dự đoán trên test chính thức, chưa có precision, recall, F1, mAP hay FPS của mô hình cuối.
- Chưa xác minh chất lượng crop bằng CNN hoặc độ ổn định ID bằng ByteTrack. Những phép đo này thuộc giai đoạn tích hợp.

<a id="tai-lap"></a>
## 12. Cách tái lập và ghi nhận thí nghiệm tiếp theo

### 12.1. Chạy lại trên máy đã có dữ liệu

Từ thư mục gốc repo, dùng môi trường riêng để tránh nhầm với package `src` của detector cũ. Nếu đã có `.venv` thì chỉ cần kích hoạt.

```bash
cd detection_yolo
source .venv/bin/activate
uv pip check
python -m src.prepare_dataset
python -m src.validate
python -m src.analyze_dataset
python -m src.visualize
python -m unittest discover -s tests -v
```

Khi dựng máy mới, xem [hướng dẫn môi trường](README.md) và tải ZIP Full từ [kho GTSDB](https://doi.org/10.17894/UCPH.358970EB-0474-4D8F-90B5-3F124D9F9BC6). Nếu dùng ZIP Full, thay lệnh chuẩn bị mặc định ở trên bằng `python -m src.prepare_dataset --full downloads/FullIJCNN2013.zip`.

Hai phép chạy ngắn sau là tùy chọn. Chúng có thể tự tải trọng số pretrained nếu máy chưa có.

```bash
python -m src.train --smoke --device cpu
python -m src.train --check-resume --device cpu
```

Nếu cần tái tạo gói Colab sau khi sửa mã hoặc dữ liệu, chạy các lệnh sau.

```bash
python scripts/package_colab.py
(cd dist && sha256sum -c SHA256SUMS)
```

Các thư mục `dataset/`, `reports/` và `dist/` là sản phẩm được sinh local và nằm trong [.gitignore](.gitignore). Một clone sạch cần chạy các bước tương ứng để mở các liên kết tới ảnh và báo cáo trong tài liệu này.

### 12.2. Chạy trên Colab

Đặt cả hai ZIP cùng `SHA256SUMS` trong `MyDrive/TrafficSignDetection/`. Mở [notebook](notebooks/train_colab.ipynb), chọn GPU và kiểm tra các cờ ở ô cấu hình trước khi chạy tuần tự.

| Tình huống | RUN_SMOKE | RUN_TRAIN | RESUME | RUN_TEST |
|---|---|---|---|---|
| Lần đầu, kiểm tra nhanh rồi huấn luyện | True | True | False | False |
| Tiếp tục run đang dở | False | True | True | False |
| Đánh giá lại validation của run hoàn tất | False | False | False | False |
| Đánh giá cuối sau khi chốt mô hình | False | False | False | True |

Nếu muốn thử thêm 1280, đổi `IMAGE_SIZE` và kiểm tra `RUN_NAME` mới, giữ nguyên dataset. Khi resume phải chọn lại đúng cấu hình của run đang dở. Tên mặc định của baseline là `yolo11s_960_seed42`.

### 12.3. Mẫu bảng để điền sau khi huấn luyện

Ghi số đo từ `results.csv`, `environment.json`, `experiment.json` và `metrics/val/metrics.json`. Dấu gạch ngang có nghĩa là chưa đo. So sánh ở cùng thiết bị, cùng split và cùng quy trình đo tốc độ.

| Run | Batch dự kiến | Epoch tốt nhất | Conf | Precision | Recall | F1 | Biển nhỏ đúng / 23 | FP | mAP50 | mAP50–95 | ms/ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s 960 | 8 | — | — | — | — | — | — | — | — | — | — |
| YOLO11s 1280 | 4 | — | — | — | — | — | — | — | — | — | — |

Khi điền bảng, kiểm tra những ảnh mà 1280 tìm thêm biển, những ảnh mà 960 đã tìm đúng nhưng 1280 lại bỏ sót và mức thay đổi số FP. Nếu khác biệt chỉ nằm ở một vài biển, ghi rõ số lượng và ID thay vì chỉ báo phần trăm. Chốt cấu hình trên validation rồi mới đánh giá test. Báo cáo riêng kết quả chính thức 300 ID và phân tích bổ sung 299 cảnh duy nhất.

### Tài liệu đối chiếu

- Houben và cộng sự, [German Traffic Sign Detection Benchmark](https://erda.ku.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html). Khi trích dẫn học thuật, dùng bài *Detection of Traffic Signs in Real-World Images: The German Traffic Sign Detection Benchmark*, IJCNN 2013.
- Ultralytics, [YOLO11](https://docs.ultralytics.com/models/yolo11/), [huấn luyện và resume](https://docs.ultralytics.com/modes/train/), [callback](https://docs.ultralytics.com/usage/callbacks/). Các chi tiết phiên bản trong nhật ký này được đối chiếu trực tiếp với mã và log của bản 8.4.40 đã cài.
- [README của module](README.md) tập trung vào các lệnh vận hành. Nhật ký này dùng để giải thích phương pháp, bằng chứng kiểm tra và giới hạn khi diễn giải kết quả.
