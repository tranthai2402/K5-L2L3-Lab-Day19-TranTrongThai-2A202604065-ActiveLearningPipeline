# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, pretrained COCO). Giữ nguyên cùng một bộ weight cho cả baseline và tất cả các vòng train để phép so sánh là công bằng.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test, tổng 103 box: `car` 85, `truck` 7, `pedestrian` 11. Bộ test đã chốt bằng `labels/test.xml` + `labels/test.sha256` trước khi chạy baseline, và mọi vòng đều đo trên đúng bộ này (`test_sha256` trong `metrics.json` giống nhau ở cả 4 phase).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Chạy `python3 tools/al.py init --seed 42`. Lệnh này gom ảnh pool theo từng đoạn ghi, xáo trộn với seed cố định rồi chọn xen kẽ, đồng thời loại các ảnh cách nhau dưới 3 giây trong cùng đoạn. Tôi chọn theo cách này vì round 0 là điểm khởi đầu và cần **phủ rộng nhiều tình huống** (xa gần, xa, người, xe tải, chạy ban đêm) để model có nền tảng đa dạng trước khi các vòng sau bắt đầu tập trung vào ảnh khó. Kết quả 20 ảnh nằm ở `selections/round0.txt`, trải đều trên các đoạn ghi.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có)
    - Box phải khít vật thể, không vẽ thừa ra nền đường. Với xe bị che khuất một phần vẫn vẽ box bao trọn phần thấy được.
    - `car` và `truck` phân biệt theo hình dáng thân xe (xe tải có thùng hàng, cabin thấp hơn, bánh xe nhiều hơn). Khi model gợi ý nhầm class, tôi đổi class thay vì xoá rồi vẽ lại.
    - `pedestrian` chỉ dùng cho người đứng/đi bộ; bóng đèn đường, cột điện, biển báo không tính.
    - **Ảnh không có vật thể đạt tiêu chí**: vẫn đánh dấu **Đã duyệt** với 0 box.
    - Khi model gợi ý hai box chồng nhau cho cùng một vật thể (`car` và `truck` cùng vị trí), tôi giữ lại **một** box đúng class và xoá box còn lại vì đây là lỗi của model chứ không phải hai vật thể riêng. Ví dụ `d19_113.jpg` ở vòng 1 và `d19_286.jpg` ở vòng 2.
    - Ảnh vừa sửa phải tick **Đã duyệt** trước khi tải XML, nếu không lệnh import sẽ báo "Còn 1 ảnh chưa đánh dấu Đã duyệt".

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.710 | 0.827 | 0.786 | 0.806 | 0.876 | 0.394 | 0.861 |
| round0 | 20 | 0.745 | 0.830 | 0.806 | 0.818 | 0.926 | 0.518 | 0.792 |
| round1 | 35 | 0.701 | 0.796 | 0.835 | 0.815 | 0.901 | 0.322 | 0.879 |
| round2 | 50 | 0.708 | 0.806 | 0.806 | 0.806 | 0.889 | 0.329 | 0.907 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 42 / 17 / 0 / 11 / 9 | `d19_113.jpg`, `d19_286.jpg`: model dự đoán **hai class khác nhau cho cùng một vật thể** (`car` và `truck` chồng lên nhau, IoU ≈ 0,93–0,98). Đây là dấu hiệu model chưa tách được car với truck khi thân xe bị che. |
| round2 | 15 / 15 | 31 / 11 / 1 / 0 / 11 | `d19_024.jpg`, `d19_220.jpg`, `d19_184.jpg`: cùng kiểu lỗi car↔truck, và nhiều box `car` có độ tin cậy trung bình quanh 0,4–0,5 (điểm bất định cao nhất theo công thức `1 − |2c − 1|`). |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** Baseline COCO đạt mAP50 0,710. Sau khi train trên 20 ảnh có nhãn của tôi (round0), mAP50 lên **0,745** (+0,035), AP50 `car` 0,876 → 0,926 và AP50 `truck` 0,394 → 0,518. Nghĩa là 20 ảnh đầu tiên đã cải thiện rõ rệt so với COCO, chủ yếu ở lớp `car` và `truck`.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?
    - **Cải thiện nhiều nhất: `pedestrian`**, nếu xét toàn bộ chuỗi vòng: round0 → round2 là 0,792 → 0,907 (+0,115), và recall 0,273 → 0,545, precision luôn bằng 1,00 (không có FP nào). Nhờ vậy đây là lớp duy nhất đi lên **đều** qua các vòng.
    - **Kém nhất: `truck`**, AP50 0,518 (round0) → 0,322 (round1) → 0,329 (round2), precision chỉ 0,267–0,333 với 10–11 FP trên tập test chỉ có **7** box truck. Nguyên nhân là dữ liệu quá mỏng: cả pipeline chỉ thu được 8 (round0) + 9 (round1) + 3 (round2) = 20 box truck, và model thường dự đoán **trùng lặp hai class** cho cùng một vật thể — 8/13 FP ở round2 là cặp `car`+`truck` chồng lên nhau (`d19_024.jpg`, `d19_184.jpg`, `d19_220.jpg`, `d19_267.jpg`).
    - `car` cải thiện ở round0 nhưng giảm nhẹ về sau (0,926 → 0,889) do FP tăng 6 → 10 và recall giảm 0,894 → 0,847.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
    - **Bỏ sót (FN) — `d19_266.jpg`, 4 pedestrian và 1 car.** Ảnh này có **6 box trong nhãn test** và tất cả đều là vật thể nhỏ, xa, chồng lên nhau ở vùng giữa ảnh. Ở round2 model chỉ khớp được 1/6; 4 pedestrian bị bỏ sót với IoU lần lượt 0,08–0,47, tức là **box có dự đoán nhưng lệch vị trí** chứ không phải hoàn toàn không thấy. Giả thuyết: các pedestrian xa trong ảnh rất nhỏ (chiều cao 20–30 px trên ảnh 300 px), chỉ lệch vài pixel là mất IoU 0,50; thêm nữa 6 vật thể sát nhau khiến model gộp thành một khối. Ở round0 ảnh này bị bỏ sót nặng hơn (5/6 vật thể), nên vòng 1–2 đã cải thiện đáng kể ở ảnh này.
    - **Nhận nhầm (FP) — `d19_024.jpg`, model dự đoán thêm `car` (conf 0,63) và `truck` (conf 0,39) ở vùng x=114–146.** Trong nhãn test, vùng đó đã có một `car` (xtl 113, xbr 165) nên hai dự đoán này chồng lên chính vật thể đó nhưng lệch biên. Giả thuyết: model **nhân đôi** số box cho một xe, một box khớp (TP) và một box dư (FP); đây là cùng cơ chế với cặp car↔truck ở trên, cho thấy model chưa ổn định khi một vật thể có đường viền rõ và có nhiều điểm tin cậy cạnh tranh.
    - Một ví dụ FN nữa: `d19_280.jpg` — bỏ sót 1 `car` ở mọi vòng (IoU 0,0–0,05). Giả thuyết: đây là xe ở rìa trái ảnh, bị cắt bởi mép khung, nên box thật chạm x=0 và model dự đoán lệch sang phần ảnh khác.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?
    - Ảnh tôi chọn ở round0 được chọn **ngẫu nhiên có kiểm soát** (đều theo đoạn ghi, cách nhau ≥ 3 giây) → mục tiêu là **độ phủ tình huống**.
    - Ảnh model chọn ở round1–2 được chọn theo **độ bất định** (`results/roundN/scores.csv`, cột `selected_for`): ảnh có box mà confidence bằng 0,5 (bất định tối đa) được ưu tiên, mỗi vòng tối đa 15 ảnh. Ở round2, 15 ảnh được chọn cho round3 có độ bất định giảm dần từ 0,5455 (`d19_082.jpg`) xuống 0,2842 (`d19_142.jpg`).
    - **Khác biệt quan trọng:** ảnh tôi chọn phủ rộng (nhiều đoạn ghi, nhiều tình huống), còn ảnh model chọn **tập trung vào vùng model chưa chắc** — thường là xe lớn ở giữa khung hình, nơi class `car`/`truck` dễ lẫn. Đây chính là lý do tôi đoán rằng vòng 1–2 tập trung quá nhiều vào cặp class khó phân biệt và có xu hướng làm **giảm** mAP50 so với round0, dù số ảnh train tăng lên 50.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?
    - Bộ test rất nhỏ: **7 box truck** và **11 box pedestrian**. Với 7 mẫu truck, mỗi box đúng hoặc sai làm AP50 `truck` đổi hàng chục phần trăm — chênh lệch 0,322 → 0,518 giữa round1 và round0 chỉ tương đương **khoảng 1–2 box**. Vì vậy **tôi không coi chênh lệch dưới ~0,03 mAP50 là có ý nghĩa**; các kết luận về `truck` phải được xem là dấu hiệu, không phải bằng chứng.
    - Cả 30 ảnh đến từ chỉ **ba đoạn ghi**, nên tập test phản ánh đúng điều kiện của 3 đoạn ghi đó (ánh sáng, góc quay, tốc độ xe). Model có thể đạt điểm cao trên bộ này nhưng hỏng hoàn toàn trên dữ liệu khác.
    - Vì test đã chốt trước khi train nên các phép so sánh giữa các vòng là công bằng, nhưng **tôi đã dùng chính bộ test này để so sánh các vòng** — đây là điểm cần thận trọng khi kết luận "vòng nào tốt nhất".
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?
    - **Tôi dừng ở vòng 2** (50 ảnh train) vì round2 cho mAP50 0,708, **thấp hơn round0 (0,745)** và không vượt được baseline đáng kể. Thêm 15 ảnh nữa theo cùng cơ chế chọn theo bất định có nguy cơ tiếp tục dồn vào vùng car/truck dễ nhầm mà không cải thiện điểm tổng.
    - Nếu có thêm hai giờ, tôi sẽ làm theo thứ tự: (1) chạy `al.py check` và nộp phần đã hoàn thành để bảo đảm có bài hợp lệ; (2) **tập trung gán nhãn riêng cho lớp `truck`** — chọn các ảnh trong pool có nhiều xe tải, và khi gán thì **ghi rõ lý do phân class** để chống hiện tượng model dự đoán trùng car+truck; (3) chạy lại vòng 2 với cấu hình khác (ví dụ tăng `epochs`, bỏ `freeze=23` để fine-tune sâu hơn) và **lưu kết quả thí nghiệm riêng**, không dùng điểm test để chọn cấu hình; (4) chỉ chọn vòng nộp dựa trên kết quả trên **tập validation riêng**, không phải tập test 30 ảnh.
