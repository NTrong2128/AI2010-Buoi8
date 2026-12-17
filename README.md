# Báo cáo Buổi 8 – Từ hệ chuyên gia đến học máy và học sâu

**Sinh viên:** Nguyễn Danh Trọng

---

## Phần A. Câu hỏi thảo luận

### A1. Trường hợp nào nên chọn hệ chuyên gia thay vì học máy?

Hệ chuyên gia hoạt động dựa trên tập luật NẾU–THÌ do con người xây dựng, còn học máy rút ra quy luật từ dữ liệu. Vì vậy hệ chuyên gia là lựa chọn hợp lý trong các tình huống sau:

1. **Tri thức đã được hệ thống hóa:** quy trình, quy định đã có sẵn và hiếm khi thay đổi, ví dụ biểu thuế, quy chế xét học bổng, hướng dẫn xử lý sự cố máy móc.
2. **Thiếu dữ liệu:** bài toán mới hoặc hiếm gặp, chưa có đủ mẫu gán nhãn để huấn luyện mô hình.
3. **Cần minh bạch:** trong y tế, ngân hàng, pháp luật, người dùng phải biết *vì sao* hệ thống đưa ra kết luận; hệ chuyên gia truy vết được chuỗi luật đã kích hoạt.
4. **Cần kiểm soát chặt:** hành vi của hệ thống phải dự đoán được, không được “tự học” ra kết quả bất ngờ.

Ngược lại, khi quy luật quá phức tạp để mô tả bằng luật (nhận dạng chữ viết, dự đoán hành vi khách hàng) và có sẵn nhiều dữ liệu, học máy hiệu quả hơn.

### A2. Tại sao học sâu đòi hỏi lượng dữ liệu và sức tính toán lớn?

- **Số tham số khổng lồ.** Một mạng sâu có thể có từ hàng triệu tới hàng tỷ trọng số. Mỗi trọng số cần được “định hình” bởi dữ liệu; nếu dữ liệu ít, mạng ghi nhớ luôn cả nhiễu → quá khớp.
- **Tự học đặc trưng.** Khác với học máy truyền thống (con người chọn đặc trưng), học sâu nhận dữ liệu thô như điểm ảnh hay sóng âm và tự tìm đặc trưng qua nhiều lớp. Muốn đặc trưng tổng quát thì dữ liệu phải phong phú.
- **Chi phí huấn luyện.** Mỗi epoch gồm lan truyền tới, tính mất mát, lan truyền ngược và cập nhật trọng số cho toàn bộ dữ liệu; thường phải lặp hàng chục đến hàng trăm epoch. Các phép toán này chủ yếu là nhân ma trận, nên GPU/TPU (xử lý song song hàng nghìn phép tính) gần như bắt buộc.

---

## Phần B. Thực hành: phân loại hoa Iris với k-NN và MLP

**Mã nguồn:** `src/so_sanh_iris.py` – **Kết quả chạy:** `src/output.txt`

**Thiết lập thí nghiệm**
- Dữ liệu Iris: 150 mẫu, 4 đặc trưng, 3 loài.
- Chia 80% huấn luyện / 20% kiểm tra (`random_state=1`, phân tầng theo lớp) → 120 mẫu train, 30 mẫu test.
- Cả hai mô hình đều chuẩn hóa dữ liệu bằng `StandardScaler` trong một `Pipeline`.
- Ngoài tập test, đánh giá thêm bằng kiểm tra chéo 10 phần để kết quả ổn định hơn.

**Kết quả**

| | k-NN (k = 5) | MLP (2 lớp ẩn 10–10) |
|---|---|---|
| Độ chính xác trên tập test | 96,7% (29/30) | 96,7% (29/30) |
| Kiểm tra chéo 10 phần | 95,3% ± 4,3% | 94,7% ± 5,0% |
| Mẫu bị phân loại sai | 1 virginica → versicolor | 1 virginica → versicolor |

**Khảo sát tham số k của k-NN** (kiểm tra chéo 10 phần):

| k | 1 | 3 | 5 | 7 | 11 | 15 | 21 |
|---|---|---|---|---|---|---|---|
| Độ chính xác | 0,947 | 0,947 | 0,953 | 0,953 | 0,953 | **0,967** | 0,940 |

**Phân tích**
- Hai mô hình cho kết quả gần như nhau; chênh lệch nhỏ hơn độ lệch chuẩn nên không thể kết luận mô hình nào tốt hơn.
- Lỗi duy nhất rơi vào cặp versicolor – virginica, hai loài có kích thước cánh hoa chồng lấn nhau; loài setosa luôn được nhận đúng.
- Với k-NN, k quá nhỏ (1, 3) dễ bị ảnh hưởng bởi điểm nhiễu, còn k quá lớn (21) làm ranh giới quá “mượt” và giảm độ chính xác; vùng k từ 5 đến 15 cho kết quả tốt nhất.
- Kết luận: trên dữ liệu nhỏ, có cấu trúc như Iris, mô hình đơn giản (k-NN) đã đủ tốt, MLP không mang lại lợi ích rõ ràng mà lại tốn thời gian huấn luyện hơn.

---

## Phần C. Phân biệt hệ chuyên gia, học máy và học sâu

**Quan hệ:** AI ⊃ Học máy ⊃ Học sâu. Hệ chuyên gia thuộc AI nhưng không học từ dữ liệu.

| | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Cách có tri thức | Chuyên gia viết luật | Thuật toán học từ dữ liệu | Mạng nhiều lớp học từ dữ liệu thô |
| Đặc trưng | Không cần | Con người thiết kế | Mạng tự trích xuất |
| Lượng dữ liệu | Rất ít | Trung bình | Rất lớn |
| Phần cứng | CPU thông thường | CPU | GPU/TPU |
| Giải thích kết quả | Dễ | Tùy mô hình | Khó (“hộp đen”) |
| Ví dụ | MYCIN, tư vấn thuế | Lọc thư rác, dự đoán điểm | Nhận dạng ảnh, ChatGPT |

---

## Phần D. Kiến trúc cơ bản của mạng nơ-ron nhân tạo

**1. Nơ-ron nhân tạo** nhận các đầu vào x₁…xₙ, nhân với trọng số w₁…wₙ, cộng độ lệch b rồi đưa qua hàm kích hoạt f:

  y = f(w₁x₁ + w₂x₂ + … + wₙxₙ + b)

**2. Hàm kích hoạt** quyết định nơ-ron “bật” mạnh hay yếu. Thường dùng: ReLU (lớp ẩn), sigmoid (xác suất 2 lớp), softmax (xác suất nhiều lớp). Nhờ hàm kích hoạt phi tuyến, mạng nhiều lớp mới biểu diễn được quan hệ phức tạp.

**3. Cấu trúc lớp** (lấy MLP ở phần B làm ví dụ):
- Lớp vào: 4 nơ-ron, tương ứng 4 số đo của bông hoa.
- Hai lớp ẩn: mỗi lớp 10 nơ-ron, học các tổ hợp đặc trưng.
- Lớp ra: 3 nơ-ron + softmax → xác suất thuộc từng loài.

**4. Quá trình học**
1. Lan truyền tới: tính dự đoán từ đầu vào.
2. Tính hàm mất mát (entropy chéo với bài toán phân loại).
3. Lan truyền ngược: tính gradient của mất mát theo từng trọng số.
4. Cập nhật trọng số bằng hạ gradient: w ← w − η·∂L/∂w.
5. Lặp lại qua nhiều epoch cho đến khi mất mát hội tụ.
