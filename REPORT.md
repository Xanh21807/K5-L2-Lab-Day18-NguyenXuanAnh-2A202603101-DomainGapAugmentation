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

Domain gap (điểm AP50): 61.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.0 | 63.8 | 34.2 | 87.5 |
| synth_only | 38.1 | 51.1 | 25.1 | 100.0 |

Baseline `synth_only` đạt tới 100.0 điểm AP50 trên tập `test_synth` nhưng khi kiểm tra trên `test_real` chỉ còn 38.1 điểm AP50, tạo ra domain gap lên tới 61.9 điểm AP50 (recall trên ảnh thật chỉ đạt 34.6%, đúng 46/133 vật thể). Quan sát `results/synth_only_misses.jpg`, ở các ảnh như `r028.jpg` và `r020.jpg`, mô hình train hoàn toàn bằng ảnh mô phỏng bỏ sót hàng loạt xe đỗ nối đuôi kích thước nhỏ, bị che khuất một phần và người đi bộ đứng gần cột đèn ở vỉa hè. Nguyên nhân là do ảnh mô phỏng CARLA có ánh sáng, kết cấu 3D phẳng sạch và bối cảnh thông thoáng hơn, trong khi ảnh thật từ camera hành trình có tương phản gắt, bóng râm cây/nhà, vệt phản chiếu kính lái và mật độ xe đậu san sát phức tạp hơn nhiều.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

- **Lượt `thu1`** (`real=1` = 30 ảnh, `synth.count=200`, `400` bước, `imgsz=480`, `freeze=10`): Giả thuyết việc bổ sung 200 ảnh mô phỏng cho 30 ảnh thật sẽ cung cấp thêm nhiều mẫu xe và người ở đa dạng góc nhìn. Kết quả AP50 thật tăng từ 49.0 lên **59.8** (`car` 67.9, `person` 51.6), nhưng số lượng ảnh mô phỏng vẫn gấp gần 7 lần ảnh thật và còn lẫn ảnh đêm/sương mù. Quyết định lượt sau giảm số ảnh mô phỏng xuống 100, lọc bỏ ảnh đêm và sương mù, đồng thời lặp ảnh thật lên 3 lần.
- **Lượt `thu2`** (`real=3` = 90 lượt ảnh, `synth.count=100` với bộ lọc `night=0, fog=0`, chưa bật augment): Giả thuyết loại ảnh mô phỏng tối/sương mù và cân bằng tỉ lệ gần 1:1 (90 thật / 100 mô phỏng) sẽ giúp mô hình bám sát điều kiện ánh sáng ban ngày của tập thật. Kết quả AP50 thật tăng tiếp lên **62.2** (`person` tăng lên 58.6, `car` 65.8, precision 75.2%). Quyết định giữ nguyên tập dữ liệu đã lọc của `thu2` làm nền để đo riêng tác động của augmentation đơn giản.
- **Lượt `thu3`** (giữ nguyên dữ liệu `thu2`, chỉ bật augmentation đơn giản: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `translate=0.1`, `scale=0.3`): Giả thuyết biến đổi lật ngang, màu sắc và tỉ lệ giúp tránh học vẹt 30 ảnh thật gốc. Kết quả AP50 thật đạt **61.7** (`car` tăng lên 66.7, recall chung tăng từ 59.4% lên 60.2%, `person` giảm nhẹ còn 56.7 do một số người nhỏ bị thu nhỏ thêm ở `imgsz=480`). Kiểm tra `results/thu3_batch.jpg` (như `r061.jpg`, `r057.jpg`, `m060.jpg`) thấy các box vẫn ôm sát xe và người sau khi lật, đổi màu và thu phóng. Quyết định giữ bộ augment đơn giản này và bổ sung kỹ thuật nâng cao ở lượt kế tiếp.
- **Lượt `thu4`** (giữ `thu3`, bật thêm augmentation nâng cao: `mosaic=0.7` và `offline` với `copies=1`, `apply_to="synth"`, `style="fda"`, `paste_car=3`, `paste_person=2` tạo thêm 100 ảnh biến đổi): Giả thuyết đổi phong cách FDA theo ảnh `real_train`, dán thêm vật thể cỡ nhỏ và ghép mosaic sẽ thu hẹp khoảng cách miền màu sắc và tăng mẫu vật nhỏ. Kết quả `car` tăng mạnh từ 66.7 lên **71.5**, còn `person` giảm về **50.6**, AP50 thật đạt **61.0**. Kiểm tra `results/thu4_augmented.jpg` cho thấy màu sắc ảnh CARLA được kéo gần tông màu ảnh thật hơn nhưng đôi chỗ xuất hiện quầng màu nhẹ và vài xe dán đè gần xe buýt lớn; trong `results/thu4_batch.jpg`, box sau mosaic vẫn khớp chính xác vật thể. Nhận thấy `imgsz=480` và `freeze=10` giới hạn khả năng học vật thể nhỏ từ dữ liệu đã làm giàu, quyết định nâng cấu hình train ở `thu5`.
- **Lượt `thu5`** (giữ FDA + dán vật thể + mosaic từ `thu4`, điều chỉnh `real=4` = 120, `synth.count=120` với `night=0, fog=0`, `augmented=120`, tăng `imgsz=640`, `iterations=800`, `freeze=0`, `scale=0.4`): Giả thuyết độ phân giải 640 và mở khóa toàn bộ backbone (`freeze=0`) với 800 bước sẽ giúp phát hiện tốt cả xe và người kích thước nhỏ. Kết quả AP50 thật tăng vọt lên **71.8** (`car` **78.0**, `person` **65.5**, recall 66.9%, precision 75.4%). Quan sát `results/thu5_augmented.jpg`, `results/thu5_batch.jpg` (`m017.jpg`, `r071.jpg`, `m023.jpg`) và `results/thu5_misses.jpg` (`r028.jpg`, `r019.jpg`, `r020.jpg`), các box vẫn chính xác sau biến đổi và phần lớn xe, người ở khoảng cách trung bình–xa đều đã được nhận diện (89/133 TP), chỉ còn sót một số vật quá nhỏ ở rìa xa hoặc bị che gần hết.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.0 | 63.8 | 34.2 | 56.4 | 72.1 | 87.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 38.1 | 51.1 | 25.1 | 34.6 | 83.6 | 100.0 |
| thu5 | 120+120+120 | 800 | 640 | 0 | 71.8 | 78.0 | 65.5 | 66.9 | 75.4 | 99.6 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 62.2 | 65.8 | 58.6 | 59.4 | 75.2 | 97.6 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 61.7 | 66.7 | 56.7 | 60.2 | 76.2 | 100.0 |
| thu4 | 90+100+100 | 400 | 480 | 10 | 61.0 | 71.5 | 50.6 | 58.6 | 72.9 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 59.8 | 67.9 | 51.6 | 59.4 | 73.1 | 97.8 |

Cấu hình được chọn là **`thu5`** với AP50 trên ảnh thật đạt **71.8**, cải thiện **+22.8 điểm AP50** so với baseline `real_only` (49.0) và vượt 33.7 điểm so với `synth_only` (38.1). Việc kết hợp chọn lọc ảnh mô phỏng ban ngày không sương mù, lặp cân bằng dữ liệu thật, đổi phong cách FDA, dán vật thể nhỏ, mosaic cùng `imgsz=640` và `freeze=0` đã khắc phục hiệu quả domain gap.

Giới hạn của bằng chứng hiện tại là toàn bộ 7 lượt chạy đều được so sánh và chọn lọc trên cùng một tập `test_real` chỉ gồm 24 ảnh (107 mẫu `car` và đặc biệt chỉ có 26 mẫu `person`). Vì cỡ mẫu đánh giá nhỏ và được dùng lặp đi lặp lại để ra quyết định qua nhiều vòng thử nghiệm, điểm số 71.8 có nguy cơ bị khớp thiên lệch (overfit gián tiếp) vào đặc thù của 24 ảnh này; do đó hiệu quả thực tế cần được kiểm chứng thêm trên tập ảnh chấm độc lập.
