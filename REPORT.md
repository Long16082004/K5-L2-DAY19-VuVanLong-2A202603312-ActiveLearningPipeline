# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO), dùng chung cho baseline và mọi vòng. Cấu hình giữ nguyên giữa các vòng: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 110 box: `car` 82, `truck` 5, `pedestrian` 23. Có 4 ảnh không có vật đạt tiêu chí (d19_035, d19_068, d19_139, d19_267), vẫn được duyệt với 0 box. Lớp `truck` chỉ có 5 box nên AP50 của lớp này sẽ dao động mạnh.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42` và giữ nguyên danh sách gợi ý. 20 ảnh trải trên 7 đoạn ghi: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh. Hai ảnh cùng đoạn cách nhau trên 3 giây. Tôi giữ danh sách này vì tập train đầu cần nhiều bối cảnh khác nhau (đường phố, ánh sáng, mật độ xe) thay vì nhiều ảnh gần giống nhau từ một đoạn. Nhãn vòng 0 có 51 box: `car` 42, `truck` 4, `pedestrian` 5 (đã bỏ box rơ-moóc khung lưới ở d19_007 và d19_047 theo guideline). Số `pedestrian` và `truck` còn ít, nên tôi kỳ vọng các vòng active learning sẽ bổ sung hai lớp này.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Ô tô con kéo rơ-moóc hoặc đồ phía sau: chỉ gán ô tô là `car`, box dừng ở cản sau, không gán phần bị kéo (mở rộng quy tắc "Xe kéo rơ-moóc" sang xe con). Ví dụ d19_220: pickup thùng thấp có giá chở đồ kéo rơ-moóc → pickup là `car`, rơ-moóc không gán.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

…

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | … | … | … |
| round2 | … | … | … |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) …
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? …
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) …
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? …

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? …
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? …
