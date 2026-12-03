# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** YOLO26n COCO (`yolo26n.pt`) cho baseline và cả ba vòng train. Cấu hình train giữ 50 epoch, ảnh 640 và `freeze=23`.
- **Bộ test** 30 ảnh, gồm 80 box `car`, 8 `truck` và 10 `pedestrian`. Bộ test đã chốt trước khi đo baseline.
- **Chọn vòng 0** Dùng `al.py init --seed 42` để lấy 20 ảnh từ cả bảy đoạn ghi trong pool, mỗi đoạn 2–3 ảnh. Cách lấy này giúp vòng đầu có nhiều đoạn ghi và điều kiện ánh sáng, đồng thời bảo đảm ảnh cùng đoạn cách nhau ít nhất 3 giây.
- **Gán nhãn** Có dùng AI để phác box cho test và vòng 0, sau đó duyệt tay từng ảnh. Áp dụng ngưỡng chiều cao 16 px theo guideline. Ví dụ, bỏ hai box xe cao 13 và 14 px ở `d19_214.jpg` khi kiểm tra XML trước lúc chốt test.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.654 | 0.796 | 0.796 | 0.796 | 0.884 | 0.337 | 0.741 |
| round0 | 20 | 0.754 | 0.901 | 0.837 | 0.868 | 0.933 | 0.571 | 0.758 |
| round1 | 35 | 0.779 | 0.840 | 0.857 | 0.848 | 0.936 | 0.605 | 0.797 |
| round2 | 50 | 0.798 | 0.861 | 0.888 | 0.874 | 0.942 | 0.656 | 0.796 |

AP50 theo lớp dùng ngưỡng IoU 0,50. Precision, recall và F1 trong bảng dùng confidence từ 0,25.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 39 / 23 / 1 / 10 / 7 | `d19_288.jpg` có điểm 0,9392. Nắng chiếu trực diện, phản xạ và các dải bóng tối có thể làm đường biên xe kém rõ. |
| round2 | 15 / 15 | 26 / 13 / 0 / 3 / 7 | `d19_012.jpg` có điểm 0,8669. Dãy xe nhỏ bên trái nằm xen giữa vùng sáng và bóng cây, có thể làm model phân vân giữa các box gần nhau. |

## 4. Phân tích

- **So với baseline COCO**, vòng 2 tăng mAP50 từ 0,654 lên 0,798. AP50 của `car` tăng 0,884 → 0,942, `truck` tăng 0,337 → 0,656, và `pedestrian` tăng 0,741 → 0,796.
- **`truck` cải thiện nhiều nhất** (+0,319 AP50) và vẫn có AP50 thấp nhất ở vòng 2. Một giả thuyết là fine-tuning giúp model thích nghi với cách phân lớp của lab, nhưng lớp này chỉ có 8 box test nên vài trường hợp khó cũng làm kết quả thay đổi đáng kể. `pedestrian` hầu như giữ nguyên từ vòng 1 sang vòng 2 (0,797 → 0,796). Vòng 2 không bổ sung box người đi bộ.
- **Bỏ sót ở `d19_214.jpg`.** Box `pedestrian` ở xa, rộng 5 px và cao 16 px, không có dự đoán cùng lớp đạt IoU 0,50 ở confidence từ 0,25. Kích thước sát ngưỡng có thể làm model khó tách người khỏi nền.
- **Nhận nhầm ở `d19_184.jpg`.** Model dự đoán `truck` ở mép trái với confidence 0,6892, nơi ảnh có một phần xe buýt bị cắt. Guideline loại xe buýt. Phần thân xe lớn nhìn thấy ở mép ảnh có thể giống xe tải khi thiếu ngữ cảnh.
- Vòng 0 lấy mẫu đều theo đoạn ghi. Các vòng sau ưu tiên ảnh có dự đoán bất định, như ảnh ngược sáng và ảnh có nhiều xe đỗ sát nhau. mAP50 tăng qua các vòng, nhưng F1 giảm từ 0,868 xuống 0,848 ở vòng 1 trước khi lên 0,874 ở vòng 2. Bài này chưa có đối chứng lấy mẫu ngẫu nhiên với cùng ngân sách để tách tác động của cách chọn ảnh khỏi lợi ích của việc có thêm nhãn.

## 5. Giới hạn

- Test chỉ có 30 ảnh từ ba đoạn ghi. Các ảnh trong cùng đoạn có thể tương quan, và số box theo lớp chênh lệch lớn. Kết quả phản ánh bộ test này, với mức bất định cao hơn cho `truck` và `pedestrian` vì có ít ví dụ. Khi duyệt nhãn gợi ý, vẫn có khả năng giữ lại thiên lệch của box ban đầu.
- Dừng sau vòng 2 vì đã hoàn thành các vòng bắt buộc. Nếu có thêm hai giờ, có thể duyệt tiếp các ảnh vòng 3 do model chọn và so sánh với một tập lấy mẫu ngẫu nhiên cùng kích thước, giữ nguyên cấu hình và bộ test.
