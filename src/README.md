### Xây dựng Loss Function & Models

#### Công thức tính toán siêu tham số từ dữ liệu huấn luyện:
* **Weighted BCE Loss (`pos_weight`)**:
  $$\text{pos\_weight} = \frac{N_{\text{negative}} (\text{nhãn 0})}{N_{\text{positive}} (\text{nhãn 1})} = \frac{N_{\text{real}}}{N_{\text{fake}}}$$

* **Focal Loss ($\alpha, \gamma$)**:
  * $\alpha$ tính theo tỷ lệ mẫu để cân bằng lớp thiểu số:
    $$\alpha = \frac{N_{\text{real}}}{N_{\text{total}}} \implies 1 - \alpha $$
    Khi đó mẫu Real (nhãn 0) nhận trọng số $1 - \alpha$, gấp $\approx 5$ lần mẫu Fake (nhãn 1, trọng số $\alpha$).
  * $\gamma$ tính theo tỷ lệ mất cân bằng $IR = \frac{N_{\text{majority}}}{N_{\text{minority}}}$:
    $$\gamma \approx \min(2.0, \log_2(IR)) = \min(2.0, \log_2(5))$$
    *(Với tập nén nặng $c40$, giảm $\gamma$ xuống $1.0$ hoặc $1.5$ để ổn định gradient tránh nhiễu khối).*

* **Class-Balanced Focal Loss ($\beta, \gamma$)**:
  * $\beta$ xác định từ tổng số mẫu huấn luyện $N$:
    $$\beta = \frac{N - 1}{N} $$
  * Số lượng mẫu hiệu quả: $E_n = 1 - \beta^n$, trọng số $W_i = \frac{1 - \beta}{1 - \beta^{N_i}}$, sau đó chuẩn hóa về tổng số lớp (2).
---
### Đánh giá mô hình bằng Validation ROC-AUC (Area Under the ROC Curve)
#### 1. Cách tính và ý nghĩa của ROC-AUC
* **Cách đánh giá:** Khi dự đoán một khuôn mặt, mô hình xuất ra một xác suất liên tục $p \in [0, 1]$ (xác suất là ảnh giả). Thay vì chọn cứng một ngưỡng cố định (ví dụ $0.5$) để phân loại, đường cong ROC sẽ quét qua **mọi ngưỡng phân loại có thể** (từ $0.0$ đến $1.0$) và vẽ biểu đồ thể hiện sự đánh đổi giữa:
  * **True Positive Rate (Recall):** Tỷ lệ phát hiện đúng các khuôn mặt giả mạo.
  * **False Positive Rate:** Tỷ lệ đoán nhầm khuôn mặt thật thành khuôn mặt giả.
* **Chỉ số AUC:** Là diện tích nằm dưới đường cong ROC, mang giá trị từ $0.5$ đến $1.0$:
  * $\text{AUC} = 0.5$: Mô hình đoán mò ngẫu nhiên.
  * $\text{AUC} \to 1.0$: Mô hình có khả năng phân tách cực tốt giữa khuôn mặt thật và giả.

#### 2. Vì sao chọn Validation ROC-AUC làm tiêu chí chính?
1. **Miễn nhiễm với mất cân bằng dữ liệu (Tỷ lệ 1 Real : 5 Fake):**
   * Nếu dùng **Accuracy** (độ chính xác thuần), một mô hình kém chỉ cần đoán *toàn bộ ảnh là Fake* thì vẫn đạt ngay **83.3% Accuracy** dù không nhận diện được bất kỳ khuôn mặt thật nào.
   * ROC-AUC đánh giá độc lập khả năng xếp hạng của cả hai lớp, nên không bị bóp méo bởi việc lớp Fake chiếm đa số.
2. **Thước đo công bằng giữa các hàm Loss khác nhau:**
   * Không thể dùng `val_loss` để so sánh vì giá trị số học của BCE (thường $\sim 0.3$) và Focal Loss (thường $\sim 0.03$) không cùng thang đo.
   * ROC-AUC đánh giá trực tiếp trên xác suất đầu ra độc lập với hàm loss, tạo ra một thước đo khách quan để biết hàm loss nào thực sự giúp mô hình phân biệt tốt nhất.
3. **Không phụ thuộc vào ngưỡng phân loại (Threshold-independent):**
   * Trong bài toán an ninh Deepfake, ngưỡng quyết định thực tế thường được điều chỉnh linh hoạt (ví dụ: siết chặt ngưỡng để tránh báo động giả).
   * ROC-AUC phản ánh năng lực cốt lõi của mạng: đảm bảo bất kỳ ảnh Fake nào cũng luôn có điểm số rủi ro cao hơn ảnh Real.

---
### Học tương phản có giám sát (Supervised Contrastive Learning - SupCon)

#### 1. Động lực & Khái niệm cốt lõi
* **Hạn chế của Cross-Entropy / Focal Loss thông thường:**
  * Các hàm mất mát phân loại truyền thống chỉ tập trung vào việc tìm một siêu phẳng phân cách (decision boundary) sao cho tách được hai lớp Real và Fake.
  * Chúng không tối ưu trực tiếp cấu trúc hình học của không gian biểu diễn (feature embedding space). Khi gặp các điều kiện khắc nghiệt như video bị nén nặng ($c40$) hoặc kiểm thử trên bộ dữ liệu lạ (Cross-dataset), các mẫu nằm gần biên giới phân lớp rất dễ bị trôi dạt và nhận diện sai.
* **Nguyên lý của SupCon:**
  * Mở rộng từ Self-Supervised Contrastive Learning (SimCLR) sang môi trường có nhãn giám sát.
  * SupCon gom **toàn bộ các mẫu cùng nhãn** (tất cả ảnh Real với nhau, tất cả ảnh Fake với nhau) lại gần nhau trên mặt cầu đơn vị (Hypersphere), đồng thời **đẩy xa các cụm khác nhãn** ra xa nhau nhất có thể.
  * Nhờ đó, mô hình học được các đặc trưng mang tính bản chất của khuôn mặt thật và dấu vết sinh ảnh giả, thay vì chỉ "học vẹt" các đặc điểm bề mặt.

---

#### 2. Công thức toán học của SupCon Loss
Trong bài toán trích xuất frame từ video (chế độ **Single-View SupCon** trên một batch kích thước $B$):

$$\mathcal{L}_{\text{SupCon}} = \sum_{i \in I} \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(\mathbf{z}_i \cdot \mathbf{z}_p / \tau)}{\sum_{a \in A(i)} \exp(\mathbf{z}_i \cdot \mathbf{z}_a / \tau)}$$

**Giải thích các thành phần trong công thức:**
* $\mathbf{z}_i = \frac{\mathbf{h}_i}{\|\mathbf{h}_i\|_2}$: Vector biểu diễn của mẫu $i$ sau khi đi qua Projection Head và được **chuẩn hóa $L_2$** (nằm trên mặt cầu đơn vị).
* $\mathbf{z}_i \cdot \mathbf{z}_p$: Tích vô hướng tương đương với độ tương đồng Cosine (Cosine Similarity) giữa mẫu anchor $i$ và mẫu $p$.
* $P(i) \equiv \{p \in A(i) : y_p = y_i\}$: Tập hợp tất cả các mẫu **Positive** trong batch có cùng nhãn với anchor $i$ ($p \neq i$).
* $|P(i)|$: Số lượng mẫu positive của anchor $i$.
* $A(i) \equiv I \setminus \{i\}$: Toàn bộ các mẫu còn lại trong batch ngoại trừ chính anchor $i$.
* $\tau$ (`temperature`, mặc định $= 0.07$): Tham số nhiệt độ điều chỉnh độ gắt của hàm Softmax. $\tau$ càng nhỏ sẽ càng phạt nặng các mẫu khó phân biệt (hard negatives), ép các cụm phải co cụm chặt hơn nữa.

---

#### 3. Kiến trúc Đa nhiệm kết hợp (Joint Multi-Task Learning)
Để vừa tối ưu không gian biểu diễn vừa đảm bảo xác suất phân loại nhị phân chính xác, mô hình `SupConConvNeXt` sử dụng kiến trúc song song 2 nhánh (Two-headed):

* **Hàm mất mát tổng thể (Total Loss):**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + \lambda_{\text{con}} \cdot \mathcal{L}_{\text{SupCon}}$$
  *(Trong đó $\lambda_{\text{con}}$ là hệ số cân bằng trọng số giữa mục tiêu phân loại và mục tiêu gom cụm tương phản).*

---

#### 4. Lợi ích đối với bài toán Deepfake Detection
1. **Kháng nhiễu nén cao ($c40$):** Nhiễu nén MPEG/H.264 phá hủy các chi tiết mịn tần số cao. SupCon ép mạng học được cấu trúc toàn cục vững chắc, chống hiện tượng sụp đổ đặc trưng khi nén video.
2. **Nâng cao khả năng tổng quát hóa (Generalization):** Tách biệt không gian Real/Fake với khoảng cách lề lớn (large margin), giúp vector đặc trưng dễ dàng phân loại hơn khi chuyển sang tập dữ liệu mới.
3. **Tiền đề cho Feature Fusion:** Vector 640 chiều trích xuất từ backbone sau khi train SupCon có tính phân cụm góc cực cao, rất lý tưởng để kết hợp với 36 đặc trưng Wavelet đưa vào các mô hình Machine Learning cổ điển.
