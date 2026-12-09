# ViGoEmotions Classification

**Label-Semantic and Correlation-Aware Learning for Fine-Grained Vietnamese Multi-Label Emotion Classification**

*Học ngữ nghĩa và tương quan nhãn cho bài toán phân loại cảm xúc đa nhãn chi tiết tiếng Việt.*

Research Proposal — DS201 + DS310.

| Thông tin | Nội dung |
| --- | --- |
| Nhóm / thời gian | 02 thành viên / 06 tuần |
| Dataset / backbone | UIT ViGoEmotions / ViSoBERT |
| Phương pháp | Label Semantic Embedding, Pearson Correlation, SHAP |
| Mức độ | Ứng dụng và nghiên cứu thực nghiệm; không đặt mục tiêu SOTA mới |

README là tài liệu proposal của dự án, bao gồm cấu trúc **dự kiến triển khai**.
Các module và kết quả trong cấu trúc không thể hiện trạng thái đã hoàn thành.
Nội dung nghiên cứu theo phiên bản điều chỉnh ngày 03/12/2026; cấu trúc thư mục
và quy ước thực nghiệm cập nhật ngày 07/12/2026. Các bước triển khai và phân công
nằm tại [mục 7 — Kế hoạch thực hiện](#7-kế-hoạch-thực-hiện--06-tuần).
Hướng dẫn viết code ở máy, push GitHub và chạy trên Kaggle nằm tại
[mục 7.4 — Quy trình máy cá nhân → GitHub → Kaggle](#74-quy-trình-máy-cá-nhân--github--kaggle).

## 1. Bối cảnh và động lực

Nhận diện cảm xúc đa nhãn cho phép xác định đồng thời nhiều cảm xúc trong một
văn bản. UIT ViGoEmotions [1] gồm 20.664 mẫu bình luận mạng xã hội tiếng Việt,
với 27 loại cảm xúc chi tiết và nhãn Neutral. Văn bản thường chứa emoji, tiếng
lóng và cách diễn đạt không chuẩn. ViSoBERT [2], được huấn luyện trước trên văn
bản mạng xã hội tiếng Việt, là backbone phù hợp.

Linear Classification Head không trực tiếp khai thác ngữ nghĩa của nhãn.
Trong khi đó, tên và mô tả nhãn chứa thông tin bổ trợ; các nhãn cũng có thể tương
quan dương hoặc âm. Ví dụ, Joy có thể xuất hiện cùng Gratitude, Love hoặc
Excitement. Kế thừa hướng nghiên cứu [3], đề tài kết hợp label embeddings và
Pearson Correlation để kiểm chứng hiệu quả trên tiếng Việt, đồng thời dùng
SHAP [4] để giải thích dự đoán.

## 2. Mục tiêu và câu hỏi nghiên cứu

Xây dựng ba cấu hình E1, E2, E3 trên cùng backbone; đánh giá đóng góp của ngữ nghĩa
và tương quan nhãn, phân tích nhãn hiếm, mẫu đa nhãn và giải thích dự đoán.

- **RQ1:** Label semantics có cải thiện Macro-F1 và Micro-F1 so với Linear Head không?
- **RQ2:** Bổ sung Pearson Correlation có cải thiện kết quả so với chỉ dùng ngữ nghĩa nhãn không?
- **RQ3:** Những nhãn nào được hưởng lợi hoặc giảm hiệu quả, đặc biệt nhãn hiếm và mẫu đa nhãn?
- **RQ4:** SHAP cho thấy sự khác biệt nào về đóng góp của token giữa các mô hình?

## 3. Dữ liệu và phạm vi nghiên cứu

### 3.1. Bộ dữ liệu

Sử dụng `uitnlp/vigoemotions` [5] với các split train/validation/test do tác giả
cung cấp. Kiểm tra schema và quy tắc xử lý Neutral trước khi xác định số chiều
đầu ra $L$.

### 3.2. EDA

Phân tích độ dài văn bản, tần suất nhãn, số nhãn trên mỗi mẫu, mất cân bằng,
đồng xuất hiện và heatmap tương quan Pearson trên tập train.

### 3.3. Tiền xử lý

Kiểm tra dữ liệu thiếu, trùng lặp và nhãn không hợp lệ; giữ emoji và đặc trưng
mạng xã hội phù hợp ViSoBERT; sử dụng tokenizer tương ứng, padding, truncation
và mã hóa multi-hot. Dùng cùng pipeline cho cả ba mô hình.

## 4. Phương pháp đề xuất

| Cấu hình | Phương pháp | Mục đích |
| --- | --- | --- |
| E1 | ViSoBERT + Linear Head | Baseline |
| E2 | ViSoBERT + Label-Semantic Head | Ngữ nghĩa nhãn |
| E3 | ViSoBERT + Correlation-enhanced Label-Semantic Head | Tương quan bổ sung |

### 4.1. E1 — Linear Head

ViSoBERT mã hóa văn bản $x$ thành vector $h$. Linear Layer tạo logits cho $L$
nhãn, sau đó sigmoid cho xác suất dự đoán.

$$
h = \operatorname{ViSoBERT}(x), \qquad z = Wh + b, \qquad p = \operatorname{sigmoid}(z)
$$

Huấn luyện bằng `BCEWithLogitsLoss` trên logits và multi-hot ground truth.
E1 không trực tiếp sử dụng ngữ nghĩa hoặc tương quan nhãn.

### 4.2. E2 — Label-Semantic Head

**Bước 1.** Xây dựng mô tả ngắn gọn, nhất quán bằng tiếng Việt dựa trên định nghĩa
nhãn, không sử dụng mẫu test.

| Nhãn | Mô tả minh họa |
| --- | --- |
| Joy | Cảm giác vui vẻ, hạnh phúc khi gặp điều tích cực. |
| Sadness | Cảm giác đau buồn, mất mát hoặc không hạnh phúc. |
| Anger | Cảm giác bực tức hoặc phẫn nộ trước một sự việc. |
| Gratitude | Cảm giác trân trọng và cảm kích trước sự giúp đỡ. |
| Excitement | Trạng thái hào hứng, mong chờ một điều thú vị. |
| Neutral | Văn bản không biểu đạt rõ một cảm xúc cụ thể. |

**Bước 2.** Mã hóa trước mô tả nhãn bằng ViSoBERT, tạo ma trận $E$ kích thước
$L \times d$. Các embedding được giữ cố định trong huấn luyện.

$$
e_i = \operatorname{stopgrad}\bigl(\operatorname{ViSoBERT}(\mathrm{description}_i)\bigr)
$$

**Bước 3.** Chiếu vector văn bản và vector nhãn vào cùng không gian bằng các
ma trận học được $W_h$, $W_e$; tính Cosine Similarity, hệ số scale $\tau$ và bias.

$$
z_i = \tau \cdot \operatorname{cosine}(W_h h, W_e e_i) + b_i, \qquad p_i = \operatorname{sigmoid}(z_i)
$$

Tối ưu `BCEWithLogitsLoss` tương tự E1.

### 4.3. E3 — Correlation-enhanced Label-Semantic Head

**Bước 1.** Từ multi-hot vector của tập train, tính ma trận Pearson $C$ kích thước
$L \times L$. Hệ số dương biểu thị xu hướng đồng xuất hiện; hệ số âm biểu thị ít
đồng xuất hiện hơn kỳ vọng khi độc lập; gần 0 biểu thị không có tương quan tuyến
tính rõ ràng. Ma trận được giữ cố định, không sử dụng nhãn dev/test.

**Bước 2.** Đặt đường chéo bằng 0, thay giá trị không xác định do phương sai bằng
0 bằng 0; chuẩn hóa mỗi hàng theo tổng trị tuyệt đối, giữ hàng toàn 0 nếu tổng
bằng 0 và bảo toàn dấu tương quan.

**Bước 3.** Làm giàu label embeddings bằng residual connection:

$$
E' = E + \alpha \widetilde{C} E
$$

$E$ là embedding ban đầu; $\widetilde{C}$ là ma trận đã chuẩn hóa; $\alpha$ điều
chỉnh ảnh hưởng tương quan, lựa chọn trên validation. Khi $\alpha = 0$, cấu hình
trở về E2.

**Bước 4.** Thay $E$ bằng $E'$ trong classification head của E2:

$$
z_i = \tau \cdot \operatorname{cosine}(W_h h, W_e e'_i) + b_i, \qquad p_i = \operatorname{sigmoid}(z_i)
$$

Dùng `BCEWithLogitsLoss`; không yêu cầu Graph Neural Network, custom loss hay
attention phụ thuộc ngữ cảnh.

### 4.4. Giải thích mô hình bằng SHAP

Sau huấn luyện, chọn khoảng 20–30 mẫu test đại diện, gồm mẫu đúng, sai, bỏ sót
nhãn và đa nhãn. Dự đoán bằng E1/E2/E3 trên cùng mẫu; tính SHAP theo nhãn được
chọn, trực quan hóa đóng góp dương/âm của token và so sánh giữa mô hình.
SHAP hỗ trợ phân tích định tính, không trực tiếp chứng minh ảnh hưởng nhân quả
của correlation.

### 4.5. Tóm tắt kiến trúc và lưu ý thiết kế

| Thành phần | E1 — Baseline | E2 — Semantic | E3 — Correlation-aware |
| --- | --- | --- | --- |
| Mã hóa văn bản | ViSoBERT → $h$ | ViSoBERT → $h$ | ViSoBERT → $h$ |
| Biểu diễn nhãn | Không dùng label embeddings | Mô tả nhãn → $E$ cố định | $E' = E + \alpha \widetilde{C}E$, với $\widetilde{C}$ từ train |
| Head | Linear Head | Cosine Head | Cosine Head với $E'$ |
| Đầu ra | Logits → sigmoid | Logits → sigmoid | Logits → sigmoid |

Ba mô hình huấn luyện độc lập với `BCEWithLogitsLoss`; đánh giá F1, ablation,
error analysis và SHAP.

Giữ Cosine Similarity thay vì Attention theo thiết kế proposal gốc; giữ dấu
tương quan và embedding cố định. Tương quan âm không nhất thiết là đối lập
ngữ nghĩa. E1 vs E2 chưa cô lập hoàn toàn ngữ nghĩa; có thể bổ sung đối chứng
random embeddings nếu còn thời gian.

## 5. Thiết kế thực nghiệm và chỉ số đánh giá

### 5.1. Thiết lập

Dùng chung ViSoBERT, dataset, tokenizer, max length, tiền xử lý,
`BCEWithLogitsLoss`, AdamW, ngân sách tìm siêu tham số, số epoch tối đa và early
stopping. Chọn checkpoint theo validation Macro-F1; chọn threshold trên
validation; chỉ đánh giá test sau khi chốt cấu hình. Tối thiểu một seed mỗi
mô hình, ưu tiên ba seed nếu tài nguyên cho phép.

### 5.2. Chỉ số

| Chỉ số | Mục đích |
| --- | --- |
| Micro-F1 | Hiệu quả tổng thể |
| Macro-F1 | Hiệu quả đồng đều giữa nhãn |
| Per-label F1 | Hiệu quả từng nhãn |
| Precision / Recall | Độ chính xác và khả năng nhận diện nhãn |
| Hamming Loss (tùy chọn) | Tỷ lệ dự đoán sai trên từng nhãn |

**Macro-F1 và Micro-F1 là hai chỉ số chính.**

### 5.3. Ablation Study

| Thành phần | E1 | E2 | E3 |
| --- | --- | --- | --- |
| ViSoBERT / Multi-hot ground truth | Có | Có | Có |
| Linear Head | Có | Không | Không |
| Label Semantic Embedding | Không | Có | Có |
| Pearson Correlation | Không | Không | Có |

- **E1 vs E2:** đánh giá toàn bộ Label-Semantic Head.
- **E2 vs E3:** đánh giá đóng góp bổ sung của correlation.
- **E1 vs E3:** đánh giá hiệu quả tổng thể.

Khảo sát $\alpha$ trên validation nếu khả thi.

### 5.4. Phân tích kết quả

So sánh F1 tổng thể và từng nhãn, nhãn phổ biến/hiếm, mẫu đa nhãn, dự đoán thừa
hoặc bỏ sót; so sánh SHAP trên cùng mẫu; báo cáo thời gian huấn luyện và tài
nguyên nếu khả thi.

## 6. Giả thuyết và đóng góp kỳ vọng

- **H1:** Ngữ nghĩa nhãn có thể cải thiện phân loại.
- **H2:** Tương quan nhãn có thể bổ trợ nhận diện cảm xúc đồng thời.
- **H3:** Hiệu quả không đồng đều do phân bố dữ liệu, mô tả nhãn và mức độ tương quan.

Các giả thuyết cần được kiểm chứng thực nghiệm.

Đóng góp: tái lập baseline; xây dựng mô tả nhãn; tích hợp embedding và Pearson
với kiến trúc tối giản; đánh giá có kiểm soát, phân tích từng nhãn và minh họa
SHAP. Không khẳng định phương pháp lần đầu được đề xuất.

## 7. Kế hoạch thực hiện — 06 tuần

### 7.1. Lộ trình tổng quan

Chia công việc thành 8 giai đoạn. Checklist bên dưới là kế hoạch cần thực hiện,
chưa đánh dấu công việc đã hoàn thành. Chỉ chuyển sang bước phụ thuộc khi đạt
tiêu chí của giai đoạn trước; E1 và phần chuẩn bị E2 có thể làm song song sau
khi thống nhất pipeline dữ liệu và thứ tự nhãn.

| Giai đoạn | Thời gian | Trọng tâm | Phụ thuộc |
| --- | --- | --- | --- |
| 1 | Tuần 1 | Môi trường, schema và EDA | Không |
| 2 | Tuần 2 | Tiền xử lý và DataLoader dùng chung | Giai đoạn 1 |
| 3 | Tuần 2–3 | Huấn luyện E1 baseline | Giai đoạn 2 |
| 4 | Tuần 2–3 | Mô tả nhãn, embeddings và E2 | Giai đoạn 2; thống nhất trainer với giai đoạn 3 |
| 5 | Tuần 3–4 | Pearson, E3 và khảo sát alpha | Giai đoạn 4; dữ liệu train từ giai đoạn 2 |
| 6 | Tuần 4–5 | Chốt cấu hình, đánh giá và error analysis | E1/E2/E3 đã hoàn tất chọn cấu hình trên validation |
| 7 | Tuần 5 | SHAP và so sánh giải thích | Giai đoạn 6 |
| 8 | Tuần 6 | Tái lập, báo cáo và slide | Giai đoạn 6–7 |

### 7.2. Các bước thực hiện chi tiết

Trong mỗi giai đoạn, viết và kiểm tra nhỏ các file `.py` trên máy, commit/push
lên GitHub, rồi lấy đúng phiên bản code trên Kaggle để chạy tác vụ nặng.
Làm lần lượt đến khi E1 chạy được từ đầu đến cuối, sau đó mở rộng E2/E3;
không cần viết xong toàn bộ dự án mới bắt đầu chạy trên Kaggle.
Thực hiện theo hướng dẫn ở mục 7.4 và phân chia nơi làm việc tại mục 7.5.

#### Giai đoạn 1 — Chuẩn bị môi trường, xác minh dữ liệu và EDA

**Mục tiêu:** hiểu đúng dữ liệu và chốt các quy ước trước khi xây mô hình.

- [ ] Kiểm tra tương thích Python, thư viện và GPU/Kaggle; thống nhất môi trường
  bằng `pyproject.toml` và `uv.lock`. Repo hiện khai báo Python 3.14; kiểm tra
  khả năng cài bộ thư viện ML trước khi chốt phiên bản sử dụng.
- [ ] Tải dữ liệu theo split chính thức; ghi phiên bản dữ liệu và backbone.
  Xác minh tên cột, kiểu dữ liệu, tên/ID nhãn và cách biểu diễn Neutral.
- [ ] Kiểm tra dữ liệu thiếu, nhãn không hợp lệ, trùng lặp trong và giữa các
  split. Ghi nhận vấn đề và thống nhất quy tắc xử lý, giữ split chính thức;
  không tự chia lại dữ liệu.
- [ ] Chốt số nhãn $L$ và thứ tự nhãn; thiết kế `label_mapping.json` làm quy ước
  dùng chung cho hai thành viên.
- [ ] Thực hiện EDA: độ dài văn bản, tần suất nhãn, số nhãn trên mỗi mẫu,
  mất cân bằng và đồng xuất hiện. Phân tích phân bố nhãn và tương quan dùng
  tập train; heatmap Pearson hoàn thiện ở giai đoạn 5.

**Đầu ra:** `01_eda.ipynb`, hình EDA, mapping nhãn và ghi chú schema/Neutral.

**Tiêu chí chuyển bước:** xác định rõ mỗi mẫu được chuyển thành vector nhãn
như thế nào, thứ tự nhãn đã thống nhất và môi trường dùng chung hoạt động.

#### Giai đoạn 2 — Xây pipeline tiền xử lý và DataLoader

**Mục tiêu:** E1/E2/E3 nhận cùng dữ liệu đầu vào và cùng ground truth.

- [ ] Xây quy tắc tiền xử lý tối thiểu, giữ emoji và đặc trưng mạng xã hội;
  hiện thực trong `preprocessing.py`.
- [ ] Mã hóa nhãn multi-hot theo mapping, lưu dữ liệu xử lý mà vẫn giữ ID mẫu
  và thông tin split để đối chiếu dự đoán sau này.
- [ ] Dùng tokenizer tương ứng ViSoBERT; chọn max length dựa trên train và
  tài nguyên, thống nhất padding/truncation cho cả ba mô hình.
- [ ] Xây `dataset.py` và DataLoader; kiểm tra một batch có input, mask và nhãn
  đúng kích thước, kiểu dữ liệu và thứ tự mẫu/nhãn.
- [ ] Thống nhất cấu hình và giao diện mô hình: nhận batch, trả logits kích
  thước `batch_size × L`; thống nhất định dạng đầu ra theo mục 11.3.

**Đầu ra:** `02_preprocessing.ipynb`, `preprocessing.py`, `dataset.py`, dữ liệu
trong `data/processed/` và cấu hình pipeline chung.

**Tiêu chí chuyển bước:** một batch đi qua pipeline thành công; multi-hot khớp
nhãn gốc; ba mô hình có thể dùng cùng DataLoader và mapping.

#### Giai đoạn 3 — Xây và huấn luyện E1 baseline

**Mục tiêu:** có baseline và quy trình huấn luyện/đánh giá dùng lại cho E2/E3.

- [x] Xây `models/baseline.py` với ViSoBERT và Linear Head; kiểm tra logits
  đúng kích thước và loss tính trực tiếp bằng `BCEWithLogitsLoss`.
- [x] Xây `trainer.py`: seed, AdamW, vòng lặp train/validation, lưu lịch sử,
  checkpoint và early stopping theo validation Macro-F1.
- [x] Xây phần tính metrics trong `evaluation.py`. Ghi rõ threshold dùng khi
  theo dõi validation và áp dụng cùng chính sách cho cả ba mô hình.
- [x] Chạy thử hai batch trên GPU để kiểm tra dữ liệu, loss và cập nhật tham số.
- [x] Huấn luyện E1 với tối thiểu một seed; chọn checkpoint và threshold bằng
  validation, lưu cấu hình, lịch sử và dự đoán validation. Chưa đánh giá test.

**Đầu ra:** `03a_training_baseline.ipynb`, `baseline.py`, trainer và metrics
dùng chung, kết quả validation trong `artifacts/experiments/E1/`.

Lần chạy Kaggle với seed 42 chọn checkpoint ở epoch 7 và ngưỡng 0,25.
Macro-F1 validation đạt 0,5471 và Micro-F1 validation đạt 0,5716.
Lần chạy này dùng `patience=3`, `dropout=0.1` và `lr=2e-5`.
Các lần chạy mới của E1 và E2 đọc mặc định từ `config.py` với
`patience=2`, `dropout=0.2` và `lr=1e-5`.

**Tiêu chí chuyển bước:** checkpoint nạp lại cho dự đoán nhất quán; metrics
validation tính được và toàn bộ cấu hình của lần chạy đã được lưu.

#### Giai đoạn 4 — Xây ngữ nghĩa nhãn và huấn luyện E2

**Mục tiêu:** kiểm chứng đóng góp của Label-Semantic Head so với E1.

- [ ] Viết `label_descriptions.csv` với mô tả tiếng Việt ngắn gọn, nhất quán,
  đủ các nhãn và đúng thứ tự mapping; hai thành viên rà soát trước khi mã hóa.
- [ ] Xây `label_embeddings.py`: mã hóa mô tả bằng ViSoBERT, lưu E kích thước
  `L × d` cùng thông tin phiên bản, tokenizer và cách pooling đã sử dụng.
  Giữ E cố định trong huấn luyện.
- [ ] Xây `models/label_semantic.py` với phép chiếu văn bản/nhãn, cosine,
  scale và bias theo mục 4.2; dùng cùng loss và giao diện với E1.
- [ ] Kiểm tra thứ tự embedding khớp mapping, E không nhận cập nhật gradient,
  còn các tham số head và backbone được tối ưu theo thiết lập đã thống nhất.
- [ ] Huấn luyện E2 với cùng pipeline và ngân sách tìm siêu tham số như E1;
  chọn checkpoint/threshold trên validation và lưu đầy đủ kết quả.

**Đầu ra:** `03b_training_semantic.ipynb`, mô tả nhãn, `label_embeddings.py`,
`label_semantic.py`, `artifacts/label_embeddings.pt` và thực nghiệm E2.

**Tiêu chí chuyển bước:** mô tả và embeddings truy được về từng nhãn; E cố định;
E2 chạy được qua trainer chung. Không yêu cầu E2 phải vượt E1 mới làm tiếp.

#### Giai đoạn 5 — Tính tương quan nhãn và huấn luyện E3

**Mục tiêu:** đo đóng góp bổ sung của Pearson trên cùng Label-Semantic Head.

- [ ] Xây `correlation.py` để tính Pearson chỉ từ multi-hot của train;
  lưu ma trận gốc và heatmap phục vụ EDA/phân tích.
- [ ] Tạo bản chuẩn hóa: xử lý giá trị không xác định, đặt đường chéo bằng 0,
  chuẩn hóa theo tổng trị tuyệt đối từng hàng và bảo toàn dấu.
- [ ] Kiểm tra hai chiều ma trận khớp mapping, không còn giá trị không hữu hạn;
  hàng có tương quan có tổng trị tuyệt đối bằng 1, hàng toàn 0 vẫn bằng 0.
- [ ] Xây `models/correlation_aware.py`, tái sử dụng head E2 với
  $E' = E + \alpha\widetilde{C}E$. Kiểm tra alpha bằng 0 cho cùng logits như
  E2 khi dùng cùng tham số, đầu vào và chế độ đánh giá.
- [ ] Chốt trước tập giá trị alpha và ngân sách khảo sát; huấn luyện, so sánh
  trên validation với cùng chính sách checkpoint/threshold. Giữ cố định E và
  ma trận tương quan, lưu riêng cấu hình/kết quả của từng alpha và seed.

**Đầu ra:** `03c_training_correlation.ipynb`, `correlation.py`,
`correlation_aware.py`, hai ma trận tương quan, heatmap và thực nghiệm E3.

**Tiêu chí chuyển bước:** không dùng nhãn validation/test để tính Pearson;
đã chọn alpha và cấu hình E3 trên validation, kể cả khi không cải thiện E2.

#### Giai đoạn 6 — Chốt thực nghiệm, đánh giá và phân tích lỗi

**Mục tiêu:** trả lời RQ1–RQ3 bằng các kết quả so sánh có kiểm soát.

- [ ] Rà soát tính công bằng: split, mapping, tokenizer, max length, loss,
  ngân sách tìm siêu tham số, seed và cách chọn checkpoint/threshold.
- [ ] Chốt cấu hình E1/E2/E3 theo validation; chạy thêm seed nếu đủ tài nguyên.
  Quy định nhóm nhãn hiếm/phổ biến theo tần suất train và cố định trước khi
  phân tích kết quả test.
- [ ] Đánh giá các cấu hình đã chốt trên test; lưu metrics, F1 từng nhãn,
  xác suất và dự đoán theo ID mẫu. Không dùng test để điều chỉnh lại mô hình,
  alpha hoặc threshold.
- [ ] Lập bảng Micro-F1, Macro-F1, precision/recall, per-label F1;
  Hamming Loss nếu có. Nếu chạy nhiều seed, báo cáo trung bình và độ lệch chuẩn.
- [ ] So sánh E1/E2, E2/E3 và E1/E3; phân tích nhãn hiếm, mẫu đa nhãn,
  dự đoán thừa/bỏ sót. Báo cáo thời gian, tài nguyên nếu ghi nhận được và
  giữ đầy đủ kết quả không cải thiện.

**Đầu ra:** `04_evaluation.ipynb`, bảng validation/test, hình so sánh và danh
sách lỗi đại diện trong các thư mục thực nghiệm/`artifacts/figures/`.

**Tiêu chí chuyển bước:** kết quả truy được về checkpoint, cấu hình và seed;
ba phép so sánh chính cùng phân tích từng nhãn đã có bằng chứng cụ thể.

#### Giai đoạn 7 — Giải thích và so sánh mô hình bằng SHAP

**Mục tiêu:** trả lời RQ4 bằng phân tích token trên cùng các trường hợp.

- [ ] Chọn và lưu ID của 20–30 mẫu test đại diện sau khi chốt mô hình,
  gồm dự đoán đúng, sai, bỏ sót nhãn và mẫu đa nhãn.
- [ ] Xây `shap_analysis.py` với hàm dự đoán tương ứng từng checkpoint;
  kiểm tra thứ tự nhãn và xác suất khớp kết quả đã lưu ở giai đoạn 6.
- [ ] Chốt cùng nhãn cần giải thích, cấu hình SHAP và ngân sách tính toán
  cho các mô hình; chạy thử một mẫu trước khi xử lý cả danh sách.
- [ ] Tính SHAP, lưu kết quả và trực quan hóa đóng góp token dương/âm;
  so sánh E1/E2/E3 trên cùng mẫu và cùng nhãn.
- [ ] Viết nhận xét gắn với dự đoán thực tế; trình bày đây là bằng chứng
  định tính, không suy diễn thành ảnh hưởng nhân quả của correlation.

**Đầu ra:** `05_shap_analysis.ipynb`, `shap_analysis.py`, danh sách mẫu,
kết quả và hình giải thích trong `artifacts/shap/`.

**Tiêu chí chuyển bước:** tối thiểu 20 mẫu có kết quả giải thích cho cả ba
mô hình theo nhãn đã chọn và có nhận xét so sánh phục vụ báo cáo.

#### Giai đoạn 8 — Hoàn thiện tái lập, báo cáo và slide

**Mục tiêu:** bàn giao kết quả nghiên cứu có thể kiểm tra và chạy lại.

- [ ] Tổng hợp bảng/hình cuối cùng; viết câu trả lời RQ1–RQ4, đối chiếu
  H1–H3 và trình bày cả kết quả âm tính, giới hạn dữ liệu/tài nguyên.
- [ ] Hoàn thiện báo cáo trong `reports/report/` và slide trong
  `reports/slides/`, thống nhất tên mô hình, số liệu và phương pháp với README.
- [ ] Bổ sung hướng dẫn môi trường, dependencies, tải dữ liệu, thứ tự chạy
  notebook, cấu hình và cách lấy checkpoints/artifacts để tái lập trên Kaggle;
  Colab là lựa chọn bổ sung nếu cần.
- [ ] Kiểm tra lại từ môi trường sạch: import package, nạp dữ liệu và
  checkpoint, tái tính metrics đã báo cáo; ghi rõ phần nào cần huấn luyện lại.
- [ ] Đối chiếu các đầu ra với tiêu chí tại mục 9; hai thành viên rà soát
  chéo báo cáo, notebook và cấu hình trước khi bàn giao.

**Đầu ra:** báo cáo, slide, README hướng dẫn tái lập và bộ kết quả cuối cùng.

**Tiêu chí hoàn thành:** người đọc có thể xác định cách tạo từng bảng/hình,
cấu hình đã dùng và kết quả tương ứng mà không cần hỏi lại nhóm.

### 7.3. Phân công theo tuần

| Tuần | Thành viên A | Thành viên B | Đầu ra |
| --- | --- | --- | --- |
| 1 | Dataset, EDA, schema | Đọc ViSoBERT, semantics, correlation | EDA, thiết kế |
| 2 | Tiền xử lý, DataLoader, E1 | Label descriptions và embeddings | E1 checkpoint, E |
| 3 | Train E1, ma trận Pearson | Xây dựng và kiểm thử E2 | E1, E2, C |
| 4 | Evaluation, threshold | E3, khảo sát $\alpha$ | Kết quả 3 mô hình |
| 5 | Ablation, per-label, error analysis | SHAP và phân tích | Bảng và hình |
| 6 | Viết dữ liệu, thực nghiệm | Viết phương pháp, kết luận | Báo cáo, slide, code |

Hai thành viên phối hợp thống nhất cấu hình, kiểm tra mã nguồn và hoàn thiện
báo cáo.

### 7.4. Quy trình máy cá nhân → GitHub → Kaggle

**Máy cá nhân là nơi phát triển code; GitHub lưu các phiên bản; Kaggle chạy
huấn luyện và các tác vụ cần GPU.** Sau mỗi phần hoàn thành, lặp lại quy trình:

```text
Viết/sửa code ở máy → kiểm tra nhỏ → commit/push GitHub
→ Kaggle lấy đúng commit → chạy thử → train → lưu kết quả
```

Các lệnh dưới đây là hướng dẫn để thực hiện khi triển khai. Các file trong
`scripts/`, `configs/` và các tham số của lệnh train là giao diện dự kiến,
chưa được hiện thực. Thay `YOUR_USERNAME`, `YOUR_REPO`, `YOUR_COMMIT_SHA`
bằng thông tin thật của repo.

#### Bước 1 — Chuẩn bị môi trường và tổ chức code ở máy

Kiểm tra phiên bản Python trên Kaggle bằng cell sau trước khi chốt môi trường:

```python
import sys
print(sys.version)
```

Repo hiện khai báo Python 3.14. Khi triển khai, cần chọn phiên bản được cả máy
và Kaggle hỗ trợ; cập nhật `requires-python` trong `pyproject.toml` và phiên bản
local trong `.python-version` cho phù hợp. Không đổi Python của Kaggle chỉ để
khớp cấu hình ban đầu của repo.

Ở máy, khai báo dependencies thực sự dùng trong `pyproject.toml`, cập nhật
`uv.lock` và thiết lập môi trường bằng `uv sync`. Không đưa `.venv/` lên GitHub.

Tổ chức các phần việc như sau; cây thư mục đầy đủ nằm ở mục 11.1:

| Nơi đặt | Vai trò |
| --- | --- |
| `src/vigoemotions_classifications/` | Logic dữ liệu, mô hình, huấn luyện, metrics và SHAP |
| `scripts/` | Điểm chạy các bước: tiền xử lý, train, đánh giá, giải thích |
| `config.py` | Cấu hình mặc định dùng chung |
| `configs/` | Vị trí dự kiến cho cấu hình riêng của các thí nghiệm |
| `notebooks/` | EDA, biểu đồ và điều phối chạy trên Kaggle |

`scripts/train.py` dùng mặc định từ `config.py` và gọi mô hình E1 cùng trainer
trong package. Notebook 03a truyền các tham số như `--data-dir`, `--output-dir`,
`--seed`, `--epochs` và `--batch-size` cho script.

#### Bước 2 — Viết từng phần và kiểm tra nhỏ ở máy

Thực hiện theo mục 7.2: pipeline dữ liệu → metrics → E1 → trainer và lệnh train.
Với mỗi phần, kiểm tra bằng vài mẫu hoặc vài batch trước khi commit:

- Nhãn và tokenizer cho kết quả đúng; batch có kích thước/kiểu dữ liệu phù hợp.
- Model trả logits `batch_size × L`, tính được loss và cập nhật được tham số.
- Checkpoint lưu/nạp được và metrics tính đúng trên dữ liệu thử.

Nếu máy không có GPU, dùng CPU với ít mẫu để kiểm tra chức năng. Kiểm tra
vận hành trên GPU và huấn luyện đầy đủ thực hiện trên Kaggle. Chỉ bổ sung E2/E3
sau khi luồng E1 đã chạy được từ đầu đến cuối.

#### Bước 3 — Chuẩn bị GitHub và push code

Nếu chưa có repo GitHub, tạo một repo trống, không tạo sẵn README để tránh
xung đột với repo trên máy. Repo local hiện đã có Git. Trong terminal ở thư mục
gốc trên máy, kiểm tra repo đã nối với GitHub chưa:

```bash
git remote -v
```

Nếu chưa có remote `origin`, thêm URL repo; ví dụ dùng HTTPS:

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
```

Trước khi commit, dự kiến bổ sung các quy tắc sau vào `.gitignore` để tránh
đưa dữ liệu và kết quả nặng lên GitHub. Đây là nội dung hướng dẫn, chưa áp dụng
vào file `.gitignore` của repo:

```gitignore
.venv/
__pycache__/
.ipynb_checkpoints/
.env
.env.*
data/raw/**
data/processed/**
!data/processed/label_mapping.json
artifacts/
```

Code, cấu hình, `uv.lock`, mapping và CSV mô tả nhãn được quản lý phiên bản.
Notebook đưa lên GitHub cần kiểm tra và xóa output chứa dữ liệu/checkpoint lớn.
`.gitignore` không loại bỏ file đã được Git theo dõi, vì vậy luôn kiểm tra danh
sách file trước khi commit.

Sau mỗi phần hoàn thành, chạy:

```bash
git status
git add .
git diff --cached --stat
git commit -m "Implement baseline training pipeline"
```

Ví dụ nếu thống nhất dùng nhánh `main`, ở lần push đầu tiên:

```bash
git branch -M main
git push -u origin main
```

Các lần sau dùng `git push`. Nếu repo dùng nhánh khác, dùng tên nhánh đã thống
nhất. Ghi lại commit vừa push để chọn đúng phiên bản khi chạy trên Kaggle:

```bash
git rev-parse HEAD
```

#### Bước 4 — Tạo notebook và lấy code trên Kaggle

Tạo một Kaggle Notebook, bật **Internet**, chọn **GPU** trong phần thiết lập
phiên chạy. Internet cần cho việc clone repo và tải thư viện/model nếu chúng
chưa được cung cấp sẵn. Notebook điều phối có thể lưu lại trong `notebooks/`.

Ví dụ sau dành cho repo public. Chạy trong một phiên Kaggle mới, khi thư mục
đích chưa tồn tại:

```python
!git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git /kaggle/working/vigoemotions
```

Sau đó chuyển vào repo và chọn commit đã push ở bước 3:

```python
%cd /kaggle/working/vigoemotions
!git checkout YOUR_COMMIT_SHA
!git rev-parse HEAD
```

Commit SHA là mã phiên bản code. Chốt SHA giúp biết chính xác mỗi kết quả được
tạo từ code nào, kể cả khi nhánh `main` tiếp tục thay đổi. Kiểm tra checkout
thành công trước khi chạy tiếp.

Với repo private, cần xác thực GitHub; lưu token trong Kaggle Secrets và dùng
cơ chế xác thực không in token ra log. Không ghi token trực tiếp vào notebook,
URL clone được lưu hoặc file cấu hình commit lên GitHub.

#### Bước 5 — Cài package và chuẩn bị dữ liệu trên Kaggle

Sau khi đã thống nhất Python và khai báo dependencies ở bước 1, cài package
của dự án trong notebook:

```python
%pip install -e .
```

Lệnh này giúp import `vigoemotions_classifications` từ thư mục `src/` mà không
cần tự chỉnh `sys.path`. Nếu thay đổi thư viện đã được import, khởi động lại
kernel rồi chạy lại các cell thiết lập cần thiết trước khi train.

`pip install` không tự áp dụng `uv.lock`. Khi dùng pip trên Kaggle, giữ ràng buộc
dependencies tương thích trong `pyproject.toml` và lưu phiên bản thực tế bằng
`pip freeze` cho mỗi lần chạy. Không mặc định môi trường Kaggle giống hệt máy
chỉ vì cùng clone một repo.

Dữ liệu có thể tải bằng pipeline của dự án hoặc gắn vào notebook dưới dạng
nguồn dữ liệu Kaggle. Kiểm tra đường dẫn thực tế trong notebook rồi truyền
vào cấu hình. Phân biệt ba vị trí:

| Đường dẫn | Công dụng |
| --- | --- |
| `/kaggle/input/…` | Nguồn dữ liệu đã gắn vào notebook; chỉ đọc |
| `/kaggle/working/ViGoEmotions-Classification/` | Vị trí clone mặc định của notebook 03a |
| `<repo_root>/artifacts/experiments/E1/seed_42/` | Kết quả E1 mặc định của notebook 03a |

Giữ split chính thức. Mapping, mô tả nhãn, embeddings và ma trận tương quan
phải khớp thứ tự nhãn; Pearson chỉ tính từ train.

#### Bước 6 — Chạy thử rồi huấn luyện

Mở `notebooks/03a_training_baseline.ipynb` trên Kaggle, gắn Dataset ViGoEmotions,
bật Internet và chọn GPU. Cell đầu tự clone nhánh `main` khi cần. Giữ
`data_dir = None` để notebook tìm thư mục trong `/kaggle/input` chứa
`label_mapping.json`, `train.jsonl` và `validation.jsonl`. Nếu có nhiều thư mục
phù hợp, điền `data_dir = Path("đường_dẫn_dataset")`.

Kiểm tra dòng **Dữ liệu** và **Thiết bị** trong cell cấu hình. Chạy cell
**Chạy thử hai batch**. Khi thấy `Smoke test passed on cuda`, chạy tiếp cell
**Huấn luyện E1**. Trainer chọn checkpoint và ngưỡng dự đoán trên validation.
Đánh giá test sau khi đã chốt cấu hình.

Khi chạy từ thư mục gốc của repo với dữ liệu trong `data/processed/`, có thể gọi
trực tiếp:

```bash
python scripts/train.py --smoke-test
python scripts/train.py --output-dir artifacts/experiments/E1/seed_42_run_02
```

#### Bước 7 — Lưu kết quả trước khi kết thúc phiên

Mỗi lần chạy lưu cấu hình, checkpoint, lịch sử, metrics và dự đoán theo mục
11.3. Bổ sung commit code và danh sách thư viện thực tế. Ví dụ sau khi thư mục
đầu ra E1 đã được tạo:

```python
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True)
(output_dir / "git_commit.txt").write_text(commit, encoding="utf-8")
environment = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
(output_dir / "environment.txt").write_text(environment, encoding="utf-8")
```

Dùng **Save Version → Save & Run All** để chạy notebook từ đầu và tạo phiên
bản lưu outputs. Cell thiết lập phải hoạt động trong phiên mới vì lần chạy này
không dùng trạng thái tương tác hiện tại. Kiểm tra phiên bản đã chạy thành công
và có đầy đủ file đầu ra trong `/kaggle/working/`.

Tải kết quả về máy hoặc lưu thành nguồn dữ liệu Kaggle để dùng ở notebook đánh
giá/SHAP. Không coi file chỉ tồn tại trong phiên tương tác là đã được lưu lâu
dài. Khi chạy lại, dùng thư mục riêng cho từng cấu hình/seed/lần chạy để tránh
ghi đè kết quả cần so sánh.

#### Bước 8 — Khi sửa code, lặp lại từ máy cá nhân

Sửa file trên máy, kiểm tra nhỏ, commit và push phiên bản mới. Ở phiên Kaggle
mới, làm lại bước 4–7 với commit SHA mới.

Nếu tiếp tục trong phiên đã clone repo, không clone lại vào cùng thư mục.
Sau khi dừng tác vụ cũ, lấy commit mới:

```python
%cd /kaggle/working/vigoemotions
!git fetch origin
!git checkout YOUR_NEW_COMMIT_SHA
```

Cài lại package nếu dependencies thay đổi; khởi động lại kernel trước khi
import và chạy lại để tránh dùng module cũ còn trong bộ nhớ. Sau đó kiểm tra
SHA và chạy với thư mục kết quả mới. Không cập nhật code giữa một lần train.

Nếu cần thử sửa nhanh trên Kaggle để tìm lỗi, đưa thay đổi đó về máy và commit
trước lần chạy chính thức tiếp theo. Giữ GitHub là nơi lưu phiên bản code dùng
để tạo kết quả báo cáo.

Tham khảo: [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks),
[clone repo GitHub](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository),
[xác thực remote GitHub](https://docs.github.com/en/get-started/git-basics/about-remote-repositories).

### 7.5. Áp dụng quy trình vào từng giai đoạn

| Giai đoạn tại mục 7.2 | Làm ở máy rồi push GitHub | Chạy trên Kaggle |
| --- | --- | --- |
| 1. Chuẩn bị và EDA | Chuẩn bị môi trường, quy ước dữ liệu, notebook EDA | Kiểm tra môi trường, tải dữ liệu và chạy EDA khi cần |
| 2. Pipeline dữ liệu | Viết preprocessing, Dataset, DataLoader; kiểm tra ít mẫu | Chạy tiền xử lý và kiểm tra với dữ liệu thực tế |
| 3. E1 | Viết model, trainer, metrics, script train và cấu hình | Chạy thử GPU, train E1, lưu checkpoint và validation metrics |
| 4. E2 | Viết mô tả nhãn, code embeddings, model và cấu hình E2 | Sinh embeddings, train E2 và lưu kết quả |
| 5. E3 | Viết Pearson, chuẩn hóa, model và cấu hình E3 | Tính tương quan từ train, khảo sát alpha và train E3 |
| 6. Đánh giá | Viết script đánh giá và phân tích | Nạp checkpoint đã chốt, chạy test và xuất kết quả |
| 7. SHAP | Viết script giải thích và quy tắc chọn mẫu | Chạy SHAP trên các checkpoint, lưu hình và kết quả |
| 8. Hoàn thiện | Tổng hợp báo cáo, slide và hướng dẫn tái lập | Xác minh notebook chạy từ đầu và lưu đầy đủ outputs |

## 8. Rủi ro và phương án dự phòng

| Rủi ro | Phương án |
| --- | --- |
| E2 không cải thiện | Phân tích mô tả nhãn và per-label F1. |
| E3 không cải thiện | Phân tích tương quan, khảo sát $\alpha$; giữ kết quả âm tính. |
| Tương quan nhãn hiếm thiếu ổn định | Kiểm tra tần suất, chuẩn hóa và hạn chế ảnh hưởng qua $\alpha$. |
| GPU hạn chế | Mixed precision, giảm batch size/max length, ưu tiên một seed. |
| SHAP tốn thời gian | Giảm số mẫu hoặc nhãn giải thích, ưu tiên giải thích cục bộ. |
| Schema / Neutral chưa rõ | Đối chiếu dataset card, paper và dữ liệu thực tế. |
| Mất cân bằng nhãn | Macro-F1, per-label F1, phân tích nhãn hiếm. |

Báo cáo đầy đủ kết quả kể cả khi phương pháp đề xuất không vượt baseline.

## 9. Tiêu chí hoàn thành

- Notebook tải dữ liệu, EDA và tiền xử lý.
- Mã nguồn E1/E2/E3 và bảng mô tả nhãn.
- Ma trận Pearson và heatmap; checkpoints và cấu hình.
- Kết quả validation/test, threshold, Macro-F1, Micro-F1 và per-label F1.
- Ablation và error analysis.
- Tối thiểu 20 mẫu SHAP.
- Báo cáo, slide, danh sách dependencies/requirements và hướng dẫn tái lập trên Kaggle;
  Colab là lựa chọn bổ sung nếu cần.

**Ngoài phạm vi:** Learnable Static Dependency, Context-aware Dependency,
Graph Neural Network, custom loss và đánh giá faithfulness chuyên sâu.

## 10. Tài liệu tham khảo

[1] Tran Quang Hung et al. (2026). *ViGoEmotions: A Benchmark Dataset for Fine-grained Emotion Detection on Vietnamese Texts*. EACL.
[ACL Anthology](https://aclanthology.org/2026.eacl-long.129/).

[2] Nam Nguyen et al. (2023). *ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing*. EMNLP.
[ACL Anthology](https://aclanthology.org/2023.emnlp-main.315/).

[3] Radhika Gaonkar et al. (2020). *Modeling Label Semantics for Predicting Emotional Reactions*. ACL.
[ACL Anthology](https://aclanthology.org/2020.acl-main.426/).

[4] Scott M. Lundberg and Su-In Lee (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
[NeurIPS Proceedings](https://papers.neurips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions).

[5] UITNLP. *ViGoEmotions Dataset Card*.
[Hugging Face](https://huggingface.co/datasets/uitnlp/vigoemotions).

Tài liệu tham khảo kế thừa từ proposal gốc, chưa xác minh lại.

## 11. Tổ chức mã nguồn và thực nghiệm

### 11.1. Cấu trúc thư mục dự kiến

```text
ViGoEmotions-Classification/
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── label_mapping.json
│   └── label_descriptions.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03a_training_baseline.ipynb
│   ├── 03b_training_semantic.ipynb
│   ├── 03c_training_correlation.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_shap_analysis.ipynb
├── src/
│   └── vigoemotions_classifications/
│       ├── __init__.py
│       ├── dataset.py
│       ├── preprocessing.py
│       ├── label_embeddings.py
│       ├── correlation.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── baseline.py
│       │   ├── label_semantic.py
│       │   └── correlation_aware.py
│       ├── trainer.py
│       ├── evaluation.py
│       ├── shap_analysis.py
│       └── utils.py
├── scripts/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── explain.py
├── configs/
│   ├── E1.json
│   ├── E2.json
│   └── E3.json
├── artifacts/
│   ├── label_embeddings.pt
│   ├── correlation_matrix.csv
│   ├── correlation_matrix_normalized.csv
│   ├── experiments/
│   │   ├── E1/
│   │   ├── E2/
│   │   └── E3/
│   ├── figures/
│   └── shap/
├── reports/
│   ├── report/
│   └── slides/
├── .venv/
├── .gitignore
├── .python-version
├── config.py
├── pyproject.toml
├── uv.lock
└── README.md
```

### 11.2. Vai trò và quy ước triển khai

- `data/raw/`: dữ liệu gốc với split train/validation/test của tác giả.
  `data/processed/`: dữ liệu đã kiểm tra và tiền xử lý. Số chiều đầu ra được chốt
  sau khi xác minh schema và quy tắc Neutral.
- `label_mapping.json`: quy định ID và thứ tự nhãn thống nhất cho multi-hot,
  mô tả nhãn, embeddings, ma trận tương quan và đầu ra mô hình.
  `label_descriptions.csv` dự kiến có các cột `label_id`, `label_name`,
  `description_vi`; mô tả không sử dụng mẫu test.
- `notebooks/`: điều phối thực nghiệm, trực quan hóa và trình bày kết quả.
  Logic dùng lại nằm trong `src/vigoemotions_classifications/`, phù hợp với
  cấu hình package `uv_build` hiện tại. Notebook huấn luyện trên Kaggle chủ yếu
  lấy code từ GitHub, thiết lập môi trường và gọi script.
- `scripts/` chứa điểm chạy E1 và là nơi đặt các lệnh tiền xử lý, đánh giá và
  SHAP khi triển khai. `configs/` là vị trí dự kiến cho cấu hình riêng của
  các thí nghiệm.
- `baseline.py`: E1 với Linear Head. `label_semantic.py`: E2 với các phép chiếu
  học được, cosine similarity, scale và bias. `label_embeddings.py` mã hóa trước
  mô tả bằng ViSoBERT để tạo ma trận E và giữ E cố định khi huấn luyện.
- `correlation.py`: tính Pearson chỉ từ multi-hot của train, lưu bản gốc để
  phân tích. Bản chuẩn hóa đặt đường chéo và giá trị không xác định bằng 0,
  chuẩn hóa từng hàng theo tổng trị tuyệt đối, giữ hàng toàn 0 và bảo toàn dấu.
- `correlation_aware.py`: E3 tái sử dụng head E2 với
  E_prime = E + alpha * C_tilde @ E. Khi alpha = 0, phép biến đổi trở về E2.
  Notebook tương ứng là `03c_training_correlation.ipynb`.
- `trainer.py`: dùng chung quy trình huấn luyện cho E1/E2/E3 với
  BCEWithLogitsLoss và ngân sách thực nghiệm tương đương. Chọn checkpoint theo
  validation Macro-F1; chọn threshold và alpha trên validation. Chỉ đánh giá
  test sau khi chốt cấu hình.
- `evaluation.py` và notebook 04: Micro-F1, Macro-F1, precision/recall, F1 từng
  nhãn, ablation E1/E2/E3, phân tích nhãn hiếm, mẫu đa nhãn và error analysis.
  `shap_analysis.py` và notebook 05: so sánh ba mô hình trên cùng 20–30 mẫu test
  đại diện và cùng nhãn được giải thích; lưu ID mẫu để tái lập.
- `config.py`: cấu hình chung và đường dẫn. `reports/report/` và
  `reports/slides/`: bản thảo báo cáo và slide. Dữ liệu, checkpoints và kết quả
  trong cây thư mục là đầu ra dự kiến, chưa được tạo ở bước thiết kế cấu trúc.

### 11.3. Quy ước lưu kết quả thực nghiệm

Mỗi seed là một lần huấn luyện độc lập. E1/E2 lưu theo `seed_<seed>/`;
E3 tách thêm mức `alpha_<alpha>/seed_<seed>/`. Tối thiểu một seed mỗi mô hình,
ưu tiên ba seed nếu tài nguyên cho phép. Alpha và seed bên dưới chỉ minh họa
cách đặt tên, chưa phải cấu hình được chọn.

```text
artifacts/experiments/E3/alpha_0.1/seed_42/
├── config.json
├── git_commit.txt
├── environment.txt
├── best_model.pt
├── thresholds.json
├── history.json
├── validation_metrics.json
├── test_metrics.json
├── per_label_metrics.json
├── per_label_test_metrics.json
├── validation_predictions.jsonl
└── test_predictions.jsonl
```

`config.json` ghi cấu hình đã dùng: backbone/revision, tokenizer, max length,
optimizer, early stopping, seed, alpha nếu có, phiên bản dữ liệu, thứ tự nhãn và
phiên bản mô tả/embedding/ma trận tương quan. `thresholds.json` ghi threshold
và cách chọn trên validation. Dự đoán lưu ID mẫu, nhãn thật, xác suất và nhãn
được dự đoán. Thời gian và tài nguyên được báo cáo khi có thể.

`fit()` hiện tạo các file cho validation, `config.json`, `history.json`,
`best_model.pt` và `thresholds.json`. `per_label_metrics.json` chứa kết quả
validation và chỉ được tạo khi truyền mapping. Các file test trong cây trên
là đầu ra cần bổ sung ở bước đánh giá sau khi chốt cấu hình. Mỗi dòng JSONL
chứa một mẫu; notebook có thể đọc bằng `pandas.read_json(path, lines=True)`.
`thresholds.json` lưu global threshold, tập giá trị khảo sát, tiêu chí Macro-F1,
split validation và quy tắc ưu tiên giá trị gần 0.5 khi hòa điểm.

Thư mục truyền vào `fit()` phải mới hoặc rỗng; hàm báo `FileExistsError` nếu
đã có dữ liệu. Khi chạy lại cùng cấu hình/seed, dùng thư mục lần chạy riêng,
ví dụ `seed_42/run_02/`. Lưu commit và environment vào thư mục sau khi `fit()`
khởi tạo kết quả. Hàm trả các metrics ở cấp ngoài cùng cùng `best_epoch`,
`threshold`, `val_loss`, `checkpoint_path` và `output_dir`.

Notebook dùng chung quy trình seed: gọi `set_seed(seed)` trước khi tạo model,
truyền cùng seed cho `build_loaders()` và cấu hình `fit()`. `fit()` áp dụng lại
seed cho giai đoạn train và generator của loader; bước này không thay thế
việc seed trước khi khởi tạo tham số. Sau `smoke_test()`, tạo lại model và
loaders trước lần huấn luyện chính thức.

Ví dụ điều phối E1 sau preprocessing (`model_rev` và `data_rev` lấy từ EDA,
`data_dir` là đối tượng `Path` trỏ đến thư mục JSONL đã xử lý và mapping,
`output_dir` là thư mục kết quả mới):

```python
from vigoemotions_classifications.dataset import build_loaders
from vigoemotions_classifications.models.baseline import BaselineModel
from vigoemotions_classifications.preprocessing import load_mapping
from vigoemotions_classifications.trainer import fit, set_seed
from config import CONFIG, DROPOUT

mapping = load_mapping(data_dir / 'label_mapping.json')
config = {
    **CONFIG,
    'backbone': 'uitnlp/visobert', 'revision': model_rev,
    'dataset': 'uitnlp/vigoemotions', 'dataset_revision': data_rev,
    'seed': 42, 'max_length': 128, 'batch_size': 16,
    'dropout': DROPOUT,
}
set_seed(config['seed'])
model = BaselineModel(config['backbone'], len(mapping), dropout=config['dropout'],
                      revision=config['revision'])
loaders = build_loaders(
    data_dir, config['backbone'], len(mapping), config['max_length'],
    config['batch_size'], seed=config['seed'], revision=config['revision'],
)
result = fit(model, loaders['train'], loaders['validation'], config,
             output_dir, mapping=mapping)
# Dùng result['checkpoint_path'] và result['threshold'] ở notebook đánh giá.
```

`git_commit.txt` ghi SHA của code đã chạy; `environment.txt` ghi thư viện thực
tế trên Kaggle. Notebook 03a lưu đầu ra trong thư mục in ở dòng **Kết quả**,
mặc định là `artifacts/experiments/E1/seed_42/` trong repo clone. Lưu cả thư mục
kết quả cùng phiên bản notebook để dùng lại checkpoint và ngưỡng khi đánh giá.

`correlation_matrix.csv` lưu Pearson gốc; `correlation_matrix_normalized.csv`
lưu ma trận dùng trong E3. `artifacts/figures/` chứa biểu đồ EDA, heatmap và
hình đánh giá; `artifacts/shap/` chứa kết quả giải thích và danh sách mẫu.

Dự kiến bỏ qua dữ liệu thô, dữ liệu xử lý, checkpoints, môi trường ảo và cache
trong Git; quản lý phiên bản code, cấu hình, mapping nhãn, mô tả nhãn và tài liệu.
