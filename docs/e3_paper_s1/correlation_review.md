# Rà soát artifact correlation E3 — 14/12/2026

Đã tạo artifact chính thức bằng
[build_label_correlation_paper_s1.py](../../scripts/build_label_correlation_paper_s1.py)
trên toàn bộ **16.531 mẫu train**, theo [đặc tả](README.md). Không đọc nhãn
validation/test, không huấn luyện classifier và không thay đổi nhãn/cạnh
sau rà soát. Tài liệu này ghi kết quả thống kê trên train, chưa đánh giá
đóng góp của correlation vào F1.

## 1. Nguồn và xác minh

| Thành phần | Kết quả |
| --- | --- |
| Artifact | `artifacts/label_correlations/E3_paper_s1/pearson_train_v1.pt` |
| Thời điểm tạo UTC | `2026-12-14T14:39:59.532599+00:00` |
| Phiên bản | `pearson_train_v1`, format 1, computed_on train |
| Shape / dtype | C: 28 × 28 float64; C̃: 28 × 28 float32; CPU, không gradient |
| Thứ tự | Đúng mapping ID 0–27; amusement đến neutral |
| Support nhãn | Nhỏ nhất 635, lớn nhất 2.868 |
| Nhãn hằng / hàng normalized toàn 0 | Không có / không có |
| Pearson, normalized | Hữu hạn, diagonal đúng đặc tả |
| L1 hàng normalized | Sai số lớn nhất so với 1: khoảng 1,19e-7 |
| Độ lệch đối xứng normalized | max \|C̃ − C̃ᵀ\| khoảng 0,107898; hợp lệ do chuẩn hóa theo hàng |
| Cặp khác nhãn | 378 = 28 × 27 / 2: 78 dương, 300 âm, không có hệ số đúng 0 |
| Nạp lại .pt | weights_only trên CPU; tensors trùng bitwise và nguồn/hash khớp |
| CSV | Hai ma trận nạp lại đúng giá trị và thứ tự trên cả hai trục |

SHA256 nguồn train:
`625ba0df4e5813403053466411104fcee16a4d201cde3790c479aba6909286d4`.

SHA256 artifact .pt:
`22f17d746f8be2b8e9b1bdb7391ca7348fbd724724d13532592e8f6243c67f45`.

Hash code module:
`3e447b3767efeba56ad0fb27aff5c954a9e922417d7fa9370c7da68f2983e6d7`.

Hash code script:
`7f70a0d7f023f2902774269c9b9bbb1b7bed6e5e58e705f5d275ff7c06b3e183`.

Hash mapping/manifest/sources, toàn bộ code hash và hash CSV/PNG có trong
[summary JSON](../../artifacts/label_correlations/E3_paper_s1/pearson_train_v1.summary.json).
Hash file .pt bao gồm metadata thời điểm tạo; lần sinh lại có thể khác hash
file dù hai tensor không đổi. Không coi hash file và hash tensor là một.

Đã đối chiếu độc lập toàn bộ 378 hệ số với công thức Pearson cho biến nhị
phân, dùng support n_i, n_j và đồng xuất hiện n_ij đếm trực tiếp từ train:

$$
r_{ij}=\frac{Nn_{ij}-n_i n_j}
{\sqrt{n_i(N-n_i)n_j(N-n_j)}}.
$$

Sai số lớn nhất so với artifact khoảng **5,99e-14**. Heatmap đã được mở và
kiểm tra tên trục/thang màu: diagonal màu xám, màu biểu diễn C gốc với miền
đối xứng khoảng ±0,411; không dùng miền màu đó để sửa hệ số.

## 2. Mười cặp dương lớn nhất

Mỗi cặp chỉ tính một lần, bỏ diagonal. Support là số mẫu mang từng nhãn;
đồng xuất hiện là số mẫu train mang cả hai. Pearson làm tròn 6 chữ số ở bảng,
giá trị đầy đủ nằm trong CSV/JSON.

| Nhãn i | Nhãn j | Pearson r | Support i | Support j | Đồng xuất hiện |
| --- | --- | ---: | ---: | ---: | ---: |
| fear | nervousness | 0,410993 | 745 | 728 | 322 |
| sadness | grief | 0,384494 | 2.785 | 747 | 620 |
| disappointment | sadness | 0,362004 | 1.522 | 2.785 | 904 |
| excitement | joy | 0,260854 | 824 | 1.614 | 359 |
| anger | annoyance | 0,247417 | 1.589 | 2.662 | 699 |
| gratitude | relief | 0,231647 | 765 | 635 | 184 |
| joy | love | 0,222300 | 1.614 | 1.175 | 395 |
| optimism | caring | 0,221736 | 1.046 | 1.062 | 286 |
| annoyance | disapproval | 0,219265 | 2.662 | 969 | 469 |
| disgust | anger | 0,207606 | 1.206 | 1.589 | 379 |

Các cặp đầu bảng có hàng trăm mẫu đồng xuất hiện, không phải hệ số lớn do
chỉ một/hai mẫu. Tuy nhiên đây là thống kê của train, chưa kiểm tra độ ổn
định bằng bootstrap hoặc dữ liệu khác. Không coi hai nhãn có r dương là
đồng nghĩa hoặc có thể thay thế nhau.

Phân biệt Pearson với trọng số sau chuẩn hóa: fear → nervousness khoảng
0,303516, nervousness → fear khoảng 0,280910, dù Pearson hai chiều cùng
0,410993. Khi rà lỗi E3 sau này, dùng đúng loại ma trận đang phân tích.

## 3. Mười cặp âm có độ lớn lớn nhất

| Nhãn i | Nhãn j | Pearson r | Support i | Support j | Đồng xuất hiện |
| --- | --- | ---: | ---: | ---: | ---: |
| amusement | sadness | -0,165678 | 2.868 | 2.785 | 95 |
| joy | annoyance | -0,141337 | 1.614 | 2.662 | 5 |
| joy | sadness | -0,128457 | 1.614 | 2.785 | 36 |
| sadness | annoyance | -0,123767 | 2.785 | 2.662 | 167 |
| amusement | anger | -0,119058 | 2.868 | 1.589 | 56 |
| love | annoyance | -0,114784 | 1.175 | 2.662 | 10 |
| optimism | annoyance | -0,111837 | 1.046 | 2.662 | 3 |
| joy | anger | -0,107268 | 1.614 | 1.589 | 0 |
| caring | annoyance | -0,105395 | 1.062 | 2.662 | 14 |
| amusement | caring | -0,104409 | 2.868 | 1.062 | 24 |

Ví dụ amusement/sadness vẫn có 95 mẫu chung. Hệ số âm biểu thị đồng xuất
hiện ít hơn kỳ vọng khi độc lập, không có nghĩa hai nhãn tuyệt đối không
đồng xuất hiện. Cặp joy/anger không xuất hiện chung trong train nhưng cũng
không đủ để tạo quy tắc cấm trong dự đoán. Giữ toàn bộ dấu âm như đặc tả.

Số cặp âm nhiều hơn số cặp dương không chứng minh đa số nhãn đối lập về
nghĩa. Mỗi mẫu train có trung bình khoảng **1,908 nhãn trên 28 chiều**;
diễn giải cần xét tần suất nhãn và tập annotation cụ thể.

## 4. Kiểm tra riêng neutral

Train có **821 mẫu** mang neutral (ID 27). Trong đó **251 mẫu** còn mang
ít nhất một nhãn khác; cộng **287 lần gán nhãn khác** trên các mẫu neutral.
Hai con số sau không cùng đơn vị: một mẫu có thể mang nhiều nhãn khác.

Cả 27 hệ số Pearson giữa neutral và nhãn khác đều âm, từ khoảng -0,091739
đến -0,005747. Điều đó không đồng nghĩa không có đồng xuất hiện. Các ví dụ:

| Nhãn đi cùng neutral | Số mẫu chung | Pearson r |
| --- | ---: | ---: |
| amusement | 49 | -0,068706 |
| annoyance | 36 | -0,072881 |
| realization | 30 | -0,005747 |
| disapproval | 22 | -0,030967 |
| disappointment | 20 | -0,053536 |

Các số này được tính trực tiếp từ vector labels của train đã xác minh hash;
chưa khảo sát nguyên nhân annotation. E3 giữ nguyên ground truth, neutral
và ma trận; không thêm quy tắc ép neutral loại trừ nhãn khác hoặc sửa nhãn
sau khi xem bảng. Nếu nghiên cứu lại annotation, tách thành protocol khác
áp dụng đồng nhất cho các mô hình.

## 5. Kết luận cho bước triển khai tiếp theo

Artifact đã đủ để tích hợp bước residual của E3: 28 nhãn đúng ID, ma trận
hữu hạn, nguồn train truy vết được, nạp lại được và hai CSV khớp artifact.
Giữ phiên bản `pearson_train_v1` cho mọi alpha/seed trong khảo sát đã chốt.
Chưa có cơ sở chọn alpha từ các hệ số này; vẫn chọn bằng validation theo
đặc tả, không theo nhận xét cảm tính về heatmap hoặc cặp nhãn.

Đầu ra nằm trong thư mục artifacts gitignored; muốn tái tạo dùng lệnh ở
[README](README.md). Script từ chối ghi đè các file đã có; khi cần sinh lại,
chọn một `--output-path` mới và kiểm tra provenance tương ứng.
