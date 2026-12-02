# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603101
Link fork GitHub: https://github.com/Xanh21807/K5-L2-Lab-Day18-NguyenXuanAnh-2A202603101-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle, GPU Tesla T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà nhãn lại toàn bộ hai tập ảnh thật, thống kê từ lệnh `labels` thu được:
- Tập `test_real` (24 ảnh): 107 `car`, 26 `person` — so với nhãn gán sẵn giữ nguyên 129, chỉnh 2, thêm 2, xóa 12.
- Tập `real_train` (30 ảnh): 140 `car`, 15 `person` — so với nhãn gán sẵn giữ nguyên 148, chỉnh 0, thêm 7, xóa 29.

Lỗi phổ biến nhất của nhãn gán sẵn từ YOLO26x là nhận nhầm phần nắp capo hoặc bóng phản chiếu kính lái của xe gắn camera ở mép dưới ảnh thành `car` (ví dụ ở `r019.jpg`, `r030.jpg`, `r050.jpg`), gán nhầm biển bảng bên đường thành `car` (như ở `r031.jpg`), đồng thời bỏ sót một số xe hoặc người ở xa/bị che khuất (ví dụ ở `r058.jpg`). Trường hợp khó quyết định nhất là các xe đỗ nối đuôi ở rất xa hoặc người đứng gần cột đèn/cây cối có kích thước phần nhìn thấy xấp xỉ ngưỡng tối thiểu 12×12 pixel (như các vật ở xa trong `r031.jpg` và `r058.jpg`), cần phóng to để kiểm tra xem có đủ rõ và đủ diện tích giữ lại hay phải xóa.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 68.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.0 | 63.8 | 34.2 | 87.5 |
| synth_only | 27.2 | 36.6 | 17.9 | 95.5 |

Baseline `synth_only` đạt tới 95.5 điểm AP50 trên tập `test_synth` nhưng khi kiểm tra trên `test_real` chỉ còn 27.2 điểm AP50, tạo ra domain gap lên tới 68.3 điểm AP50 (recall trên ảnh thật chỉ đạt 24.1%, đúng 32/133 vật thể). Quan sát `results/synth_only_misses.jpg`, ở các ảnh như `r028.jpg`, `r020.jpg` và `r015.jpg`, mô hình train hoàn toàn bằng ảnh mô phỏng bỏ sót hàng loạt xe đỗ nối đuôi, xe bị che khuất một phần và cả những xe/người đi bộ ở gần rìa ảnh. Nguyên nhân là do ảnh mô phỏng CARLA có ánh sáng, kết cấu 3D phẳng sạch và bối cảnh thông thoáng hơn, trong khi ảnh thật từ camera hành trình có tương phản gắt, bóng râm cây/nhà, vệt phản chiếu kính lái và mật độ xe đậu san sát phức tạp hơn nhiều.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

- **Lượt `thu1`** (`real=1` = 30 ảnh, `synth.count=200`, `400` bước, `imgsz=480`, `freeze=10`): Giả thuyết việc bổ sung 200 ảnh mô phỏng cho 30 ảnh thật sẽ cung cấp thêm nhiều mẫu xe và người ở đa dạng góc nhìn. Kết quả AP50 thật tăng từ 49.0 lên **51.8** (`car` 67.5, `person` 36.0), nhưng số lượng ảnh mô phỏng vẫn gấp gần 7 lần ảnh thật và còn lẫn ảnh đêm/sương mù. Quyết định lượt sau giảm số ảnh mô phỏng xuống 100, lọc bỏ ảnh đêm và sương mù, đồng thời lặp ảnh thật lên 3 lần.
- **Lượt `thu2`** (`real=3` = 90 lượt ảnh, `synth.count=100` với bộ lọc `night=0, fog=0`, chưa bật augment): Giả thuyết loại ảnh mô phỏng tối/sương mù và cân bằng tỉ lệ gần 1:1 (90 thật / 100 mô phỏng) sẽ giúp mô hình bám sát điều kiện ánh sáng ban ngày của tập thật. Kết quả AP50 thật tăng tiếp lên **54.2** (`person` tăng từ 36.0 lên 46.0, `car` 62.5, precision tăng lên 78.9%). Quyết định giữ nguyên tập dữ liệu đã lọc của `thu2` làm nền để đo riêng tác động của augmentation đơn giản.
- **Lượt `thu3`** (giữ nguyên dữ liệu `thu2`, chỉ bật augmentation đơn giản: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `translate=0.1`, `scale=0.3`): Giả thuyết biến đổi lật ngang, màu sắc và tỉ lệ giúp tránh học vẹt 30 ảnh thật gốc. Kết quả AP50 thật tăng vọt lên **61.5** (`car` tăng lên 70.5, `person` tăng lên 52.4, recall tăng từ 53.4% lên 57.1%). Kiểm tra `results/thu3_batch.jpg` (như `r061.jpg`, `r057.jpg`, `m060.jpg`) thấy các box vẫn ôm sát xe và người sau khi lật, đổi màu và thu phóng. Quyết định giữ bộ augment đơn giản này và bổ sung kỹ thuật nâng cao ở lượt kế tiếp.
- **Lượt `thu4`** (giữ `thu3`, bật thêm augmentation nâng cao: `mosaic=0.7` và `offline` với `copies=1`, `apply_to="synth"`, `style="fda"`, `paste_car=3`, `paste_person=2` tạo thêm 100 ảnh biến đổi): Giả thuyết đổi phong cách FDA theo ảnh `real_train`, dán thêm vật thể cỡ nhỏ và ghép mosaic sẽ thu hẹp khoảng cách miền màu sắc và tăng mẫu vật nhỏ. Tuy nhiên kết quả AP50 thật giảm về **56.5** (`car` 65.3, `person` 47.6). Kiểm tra `results/thu4_augmented.jpg` cho thấy màu sắc ảnh CARLA được kéo gần tông màu ảnh thật hơn nhưng đôi chỗ xuất hiện quầng màu nhẹ và vài xe dán đè gần xe buýt lớn; trong `results/thu4_batch.jpg`, box sau mosaic vẫn khớp chính xác vật thể. Nguyên nhân chính khiến kết quả giảm ở 400 bước là số lượng ảnh tăng thêm 100 bản sao trong khi `imgsz=480` còn nhỏ và 10 tầng đầu vẫn bị đóng băng (`freeze=10`). Quyết định tăng độ phân giải, số bước và mở khóa backbone ở `thu5`.
- **Lượt `thu5`** (giữ FDA + dán vật thể + mosaic từ `thu4`, điều chỉnh `real=4` = 120, `synth.count=120` với `night=0, fog=0`, `augmented=120`, tăng `imgsz=640`, `iterations=800`, `freeze=0`, `scale=0.4`): Giả thuyết độ phân giải 640 và mở khóa toàn bộ backbone (`freeze=0`) với 800 bước sẽ giúp trích xuất tốt cả xe và người kích thước nhỏ từ dữ liệu đã làm giàu. Kết quả AP50 thật đạt mức cao nhất **62.0** (`car` **71.6**, `person` **52.5**, recall **60.2%**, precision **76.2%**). Quan sát `results/thu5_augmented.jpg`, `results/thu5_batch.jpg` (`m017.jpg`, `r071.jpg`, `m023.jpg`) và `results/thu5_misses.jpg` (`r028.jpg`, `r020.jpg`, `r015.jpg`), các box vẫn chính xác sau biến đổi và mô hình tìm lại được phần lớn xe, người ở khoảng cách gần–trung bình (80/133 TP), chỉ còn sót một số vật quá nhỏ ở xa hoặc bị che khuất nặng.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.0 | 63.8 | 34.2 | 56.4 | 72.1 | 87.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 27.2 | 36.6 | 17.9 | 24.1 | 76.2 | 95.5 |
| thu5 | 120+120+120 | 800 | 640 | 0 | 62.0 | 71.6 | 52.5 | 60.2 | 76.2 | 100.0 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 61.5 | 70.5 | 52.4 | 57.1 | 73.1 | 100.0 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 54.2 | 62.5 | 46.0 | 53.4 | 78.9 | 99.8 |
| thu4 | 90+100+100 | 400 | 480 | 10 | 56.5 | 65.3 | 47.6 | 55.6 | 71.8 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.8 | 67.5 | 36.0 | 53.4 | 73.2 | 99.8 |

Cấu hình được chọn là **`thu5`** với AP50 trên ảnh thật đạt **62.0**, cải thiện **+13.0 điểm AP50** so với baseline `real_only` (49.0) và tăng **+34.8 điểm AP50** so với `synth_only` (27.2). Việc kết hợp lọc ảnh mô phỏng ban ngày không sương mù, lặp cân bằng ảnh thật, augmentation đơn giản lẫn nâng cao (FDA, dán vật thể, mosaic) cùng `imgsz=640` và `freeze=0` đã giảm đáng kể domain gap.

Giới hạn của bằng chứng hiện tại là toàn bộ 7 lượt chạy đều được so sánh và chọn lọc trên cùng một tập `test_real` chỉ gồm 24 ảnh (107 mẫu `car` và đặc biệt chỉ có 26 mẫu `person`). Vì cỡ mẫu đánh giá nhỏ và được dùng lặp đi lặp lại để ra quyết định qua nhiều vòng thử nghiệm, điểm số 62.0 có nguy cơ bị khớp thiên lệch (overfit gián tiếp) vào đặc thù của 24 ảnh này; do đó hiệu quả thực tế cần được kiểm chứng thêm trên tập ảnh chấm độc lập.
