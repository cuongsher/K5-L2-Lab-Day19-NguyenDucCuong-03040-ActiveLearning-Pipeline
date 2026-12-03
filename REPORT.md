# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng cho mọi vòng.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 84 box: 69 `car`, 8 `truck`, 7 `pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng nguyên danh sách từ `al.py init --seed 42`, trải trên 7 đoạn ghi (mỗi đoạn 2–3 ảnh). Lý do: ảnh đến từ nhiều đoạn ghi nên tập train đầu có nhiều bối cảnh và điều kiện ánh sáng khác nhau, đồng thời tránh các khung hình gần trùng nhau.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không có. Tôi dùng các quy tắc trong `docs/GUIDELINE.md`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.726 | 0.724 | 0.845 | 0.780 | 0.888 | 0.435 | 0.855 |
| round0 | 20 | 0.783 | 0.789 | 0.893 | 0.838 | 0.928 | 0.577 | 0.845 |
| round1 | 35 | 0.833 | 0.734 | 0.952 | 0.829 | 0.945 | 0.679 | 0.877 |
| round2 | 50 | 0.846 | 0.718 | 0.940 | 0.814 | 0.936 | 0.739 | 0.864 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 67 / 1 / 1 / 8 / 4 | `d19_029` (0,916), `d19_085` (0,905). Vì sao: ở `d19_029`, model gợi ý cả `truck` lẫn `car` cho cùng một xe bị che phía sau pickup. `d19_085` có nhiều xe nhỏ ở xa, bị người và xe khác che. |
| round2 | 15 / 15 | 42 / 1 / 0 / 2 / 4 | `d19_012` (0,864), `d19_237` (0,825). Vì sao: `d19_012` ngược sáng, dãy xe đỗ nhỏ và bị cây che. `d19_237` có các xe chồng nhau và khuất sau bụi cây ở bên phải. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Sau vòng 2, mAP50 tăng từ 0,726 lên 0,846. AP50 của `car` tăng từ 0,888 lên 0,936, `truck` từ 0,435 lên 0,739, `pedestrian` từ 0,855 lên 0,864. Recall tăng từ 0,845 lên 0,940, còn precision gần như không đổi (0,724 và 0,718).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất (+0,304) nhưng vẫn có AP50 thấp nhất. Một nguyên nhân có thể là COCO thường xếp pickup vào `truck`, còn bài này xếp vào `car`, nên model phải học lại ranh giới giữa hai lớp. Tập train cũng chỉ có 12 box `truck` so với 144 box `car`. `pedestrian` tăng ít nhất (+0,009), với 10 box train.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) 
  - Bỏ sót: `d19_037`, chiếc pickup trắng lớn giữa ảnh. Baseline nhận nó là `truck` với độ tin cậy 0,894, còn model vòng 2 không có dự đoán nào từ 0,25 trở lên cho xe này. Giả thuyết: nhãn train kéo pickup về `car` nhưng số ảnh còn ít, nên độ tin cậy của cả hai lớp đều thấp.
  - Nhận nhầm: `d19_220`, rơ-moóc bị nhận là `truck` (0,452). Giả thuyết: rơ-moóc có thùng và bánh giống xe tải, và baseline cũng mắc lỗi này.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Ảnh vòng 0 trải đều 7 đoạn ghi, trung bình 2,2 box mỗi ảnh và có 4 ảnh không có vật nào. Ảnh model chọn đông vật hơn (5,1 box mỗi ảnh ở vòng 1 và 3,0 ở vòng 2), nhiều xe nhỏ, bị che hoặc ngược sáng, và tập trung vào ít đoạn ghi hơn. mAP50 tăng 0,050 ở vòng 1 nhưng chỉ 0,013 ở vòng 2. Tôi không train một nhóm đối chứng với ảnh chọn ngẫu nhiên, nên chưa thể kết luận phần tăng là nhờ cách chọn ảnh hay chỉ nhờ có thêm dữ liệu.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 8 `truck` và 7 `pedestrian`, nên đúng hoặc sai một vật đã làm điểm thay đổi nhiều. Ba đoạn ghi cũng không đại diện cho mọi loại đường và thời tiết, vì vậy chênh lệch nhỏ như 0,013 giữa vòng 1 và vòng 2 chưa đủ để kết luận model tốt hơn. Nhãn test còn sót một số vật: ít nhất 8 trong 31 lỗi nhận nhầm là xe hoặc người có thật (ví dụ ở `d19_084`, `d19_266`, `d19_272`, `d19_280`), nên precision đo được thấp hơn thực tế. Tôi giữ nguyên bộ test vì đã chốt trước khi train. Nhãn train vòng 1 cũng có một xe buýt bị gán nhầm thành `truck` ở `d19_093`.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở vòng 2 vì đã đủ số vòng yêu cầu và mức tăng mAP50 đã nhỏ lại. Nếu có thêm hai giờ, tôi sẽ sửa nhãn `d19_093` rồi train lại từ vòng 1, gán 15 ảnh model đã chọn cho vòng 3, và train thêm một nhóm đối chứng với ảnh chọn ngẫu nhiên.
