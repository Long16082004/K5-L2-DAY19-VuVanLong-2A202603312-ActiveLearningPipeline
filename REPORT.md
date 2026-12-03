# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO), dùng chung cho baseline và mọi vòng. Cấu hình giữ nguyên giữa các vòng: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 106 box: `car` 87, `truck` 7, `pedestrian` 12. Có 4 ảnh không có vật đạt tiêu chí (d19_035, d19_068, d19_139, d19_267), vẫn được duyệt với 0 box. Lớp `truck` chỉ có 7 box nên AP50 của lớp này sẽ dao động mạnh.
- **Sửa bộ test trước khi xem kết quả** Sau commit chốt test đầu tiên (`c622ba7`), tôi rà lại test và phát hiện gán nhầm lớp do editor giữ lớp của box trước: ô tô và xe tải bị gán `pedestrian` (d19_049, d19_084, d19_253, d19_266), xe tải gán `car` (d19_024, d19_070), xe buýt và shuttle bị gán `car` (d19_084, d19_184), người đang đạp xe bị gán (d19_253). Tôi sửa theo guideline và chốt lại test bằng commit mới. Một lượt train thử đã chạy trước khi phát hiện lỗi, nhưng tôi chưa mở kết quả đó và đã xóa nó. Baseline và mọi vòng trong báo cáo đều đo trên bộ test đã sửa.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42` và giữ nguyên danh sách gợi ý. 20 ảnh trải trên 7 đoạn ghi: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh. Hai ảnh cùng đoạn cách nhau trên 3 giây. Tôi giữ danh sách này vì tập train đầu cần nhiều bối cảnh khác nhau (đường phố, ánh sáng, mật độ xe) thay vì nhiều ảnh gần giống nhau từ một đoạn. Nhãn vòng 0 có 50 box: `car` 40, `truck` 4, `pedestrian` 6 (đã bỏ box rơ-moóc khung lưới ở d19_007 và d19_047, bỏ xe buýt ở d19_156, sửa người mặc áo phản quang ở d19_180 từ `car` thành `pedestrian`). Số `pedestrian` và `truck` còn ít, nên tôi kỳ vọng các vòng active learning sẽ bổ sung hai lớp này.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Ô tô con kéo rơ-moóc hoặc đồ phía sau: chỉ gán ô tô là `car`, box dừng ở cản sau, không gán phần bị kéo (mở rộng quy tắc "Xe kéo rơ-moóc" sang xe con). Ví dụ d19_220: pickup thùng thấp có giá chở đồ kéo rơ-moóc → pickup là `car`, rơ-moóc không gán.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.665 | 0.837 | 0.774 | 0.804 | 0.884 | 0.385 | 0.728 |
| round0 | 20 | 0.752 | 0.889 | 0.830 | 0.859 | 0.927 | 0.688 | 0.642 |
| round1 | 35 | 0.771 | 0.869 | 0.811 | 0.839 | 0.921 | 0.675 | 0.716 |
| round2 | 50 | 0.813 | 0.865 | 0.849 | 0.857 | 0.943 | 0.786 | 0.712 |

Mọi dòng đo trên cùng bộ test 30 ảnh (`test_sha256` bắt đầu bằng b18814), cùng weight `yolo26n.pt` và cùng cấu hình. Các vòng train chạy bằng `tools/train.py` trên GPU laptop (RTX 3050 Ti), với Ultralytics 8.4.215 như trong notebook.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 45 / 15 / 0 / 9 / 16 | d19_207 (0.97), d19_097 (0.94), d19_167 (0.92): ảnh ngược sáng lúc hoàng hôn hoặc nắng gắt, nhiều xe đỗ chồng lên nhau và xe cắt ở mép ảnh, nên model cho nhiều box có độ tin cậy quanh 0,5. 6/15 ảnh thuộc đoạn R07, đoạn có rơ-moóc khung lưới mà model chưa biết nên gán vào lớp nào. |
| round2 | 15 / 15 | 31 / 8 / 0 / 4 / 9 | d19_117 (0.92): nhiều xe nhỏ ở xa và một người rất nhỏ cạnh cột đèn. d19_107 (0.76) và d19_032 (0.72): ngược sáng lúc hoàng hôn, người đi bộ nhỏ và tối. Model phân vân khi vật nhỏ, sát ngưỡng 16 px và thiếu tương phản. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 tăng từ 0.665 (baseline) lên 0.813 (round2), tức +0.148. AP50 `car` tăng từ 0.884 lên 0.943, `truck` từ 0.385 lên 0.786. Riêng `pedestrian` giảm nhẹ từ 0.728 xuống 0.712. Recall chung tăng từ 0.774 lên 0.849, precision gần như giữ nguyên (0.837 → 0.865).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất (+0.40). Baseline COCO gọi pickup là truck, trong khi guideline xếp pickup thùng thấp vào `car`. Ví dụ, baseline đoán `truck` cho pickup ở d19_037 (0.89), d19_184 (0.77) và d19_220 (0.68), nên vừa bỏ sót `car` vừa nhận nhầm `truck`. Sau train, model đã học quy ước này. `pedestrian` kém nhất và không vượt baseline: tập train chỉ có 6 + 4 + 3 = 13 box người trên 50 ảnh, ít hơn nhiều so với dữ liệu người trong COCO, nên fine-tune làm đầu phát hiện thiên về xe. Lưu ý `truck` chỉ có 7 box test, nên một box đúng hay sai đã đổi AP50 rất nhiều.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót (FN = 16 ở round2):* d19_070, xe công trình SVS (pickup lắp thùng dụng cụ cao, nhãn `truck`) chỉ được đoán `car` với độ tin cậy 0.32. Giả thuyết: ranh giới pickup thường (`car`) và pickup lắp thùng chuyên dụng (`truck`) rất mảnh, mà tập train gần như chỉ có pickup thường. d19_266: ba người đứng sát chiếc SUV mở cốp bị bỏ sót, model đoán `car` ở vùng đó. Giả thuyết: người bị xe che một phần và đứng chồng lên box xe, trong khi tập train có rất ít ví dụ người cạnh xe.
  - *Nhận nhầm (FP = 14 ở round2):* d19_253, model đoán `pedestrian` (0.57) ở (439,121)–(466,181), là người **đang đạp xe**. Guideline không gán người đạp xe nên đây là FP. Giả thuyết: phần thân trên của người đạp xe giống hệt người đi bộ, mà tập train không có ví dụ đạp xe nào để model học cách loại trừ. d19_115: model đoán `pedestrian` (0.44) ở (269,143)–(278,164). Khi xem lại `preview.jpg`, tôi thấy đó **là người thật mà nhãn test của tôi bỏ sót**, nên FP này thực ra là lỗi nhãn test chứ không phải lỗi model. Theo quy tắc, tôi không sửa test sau khi đã xem kết quả, nên giữ nguyên bộ test. Hệ quả: AP50 và precision của `pedestrian` có thể bị đánh giá thấp hơn thực tế một chút.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 chọn ngẫu nhiên có trải đều 7 đoạn ghi, nên đa số là cảnh dễ, xe vừa và rõ. Model chọn ảnh khó: ngược sáng hoặc hoàng hôn (d19_207, d19_107, d19_032), nhiều xe đỗ chồng nhau ở mép đường (d19_097, d19_129), và vật nhỏ ở xa (d19_117). Model cũng chọn lặp ở một số đoạn: 6/15 ảnh vòng 1 thuộc R07 (cảnh rơ-moóc). Các ảnh này hữu ích vì sửa đúng điểm model hay sai, nhưng ít đa dạng hơn. Số box phải xóa giảm từ 16 (vòng 1) xuống 9 (vòng 2) và không vòng nào phải đổi lớp, nghĩa là pre-label tốt dần lên.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Test chỉ gồm R04, R05 và R06 (mỗi đoạn 10 ảnh), là các đoạn **không có trong pool train**. Kết quả vì vậy đo khả năng tổng quát sang đoạn mới, nhưng chỉ trên ba bối cảnh. Mỗi lớp có ít box (`truck` 7, `pedestrian` 12), nên một vài box đúng hay sai đã đổi AP50 vài phần trăm. Mức tăng 0.752 → 0.771 giữa round0 và round1 nằm trong biên độ dao động này. Mỗi vòng chỉ train một lần với seed cố định, nên tôi không ước lượng được phương sai. Mức tăng tổng thể so với baseline (+0.15) đủ lớn để tin là có thật. Còn so sánh giữa từng vòng thì chỉ nên xem là xu hướng.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2, theo yêu cầu bắt buộc của bài. Model đã chọn 15 ảnh cho round3 (`selections/round3.txt`), nhưng tôi không làm vòng tự chọn. Nếu có thêm hai giờ, tôi sẽ: (1) làm round3 và theo dõi mAP có tiếp tục tăng không; (2) bổ sung có chủ đích ảnh có người đi bộ, người đạp xe và pickup lắp thùng chuyên dụng, vì đây là các lỗi chính; (3) train lại mỗi vòng với 2–3 seed để biết chênh lệch giữa các vòng có vượt mức dao động không; (4) so sánh active learning với chọn ngẫu nhiên cùng số ảnh, để biết lợi ích thật sự của cách chọn theo độ bất định.
