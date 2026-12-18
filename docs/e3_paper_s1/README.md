# E3 — Correlation-enhanced Label-Semantic Head

Pipeline hiện tại là **E3 v2**, gồm ablation graph và head residual/gated.
Xem [thiết kế và cách chạy v2](v2.md),
[config v2](../../configs/e3_v2_paper_s1.json),
[notebook graph/head](../../notebooks/03c_training_correlation_v2_paper_s1.ipynb)
và [CLI ablation](../../scripts/run_e3_ablation_paper_s1.py).
`train_e3_paper_s1.py` mặc định dùng config v2.

Hai head được hỗ trợ:

- `embedding_residual`: `E' = E + alpha * A @ E`, rồi tính cosine logits như E2.
- `gated_logits`: giữ semantic head E2, thêm correction logits có gate phụ thuộc văn bản.

Graph `signed` dùng normalized Pearson; `positive`, `positive_topk` và graph
xáo được mô tả trong [v2.md](v2.md). Head residual và artifact
`pearson_train_v1.pt` là các thành phần v2 đang dùng.

E3 v1 được lưu trong nhánh local `archive-old`, thư mục `archive/e3_v1/`
(commit `d769d24`), gồm source lịch sử và notebook có output. Notebook,
config, alpha-sweep runner và kiểm thử riêng của v1 đã được gỡ khỏi workspace.

## Kết quả đã rà soát

- [Đánh giá stage head](head_results_review_20261217.md): baseline thắng các cấu hình v2 đã chạy.
- [Đánh giá frozen correction probe](frozen_probe_artifact_review_20261217.md): protocol đóng băng riêng, chưa xác nhận lợi ích riêng của graph thật.
- [Rà soát artifact Pearson](correlation_review.md): artifact train-only dùng chung cho v2.

Các phần dưới ghi giao ước đầu vào và Pearson vẫn dùng trong v2.
[Nguồn nghiên cứu](sources.md) được giữ nguyên để hash của artifact tiếp tục hợp lệ.

## Đầu vào và thứ tự nhãn

| Đầu vào | Nguồn chốt |
| --- | --- |
| Dữ liệu | `data/processed_paper_s1/`, cùng manifest với E1/E2 |
| Nhãn để tính Pearson | Trường `labels` của **train.jsonl**, giữ toàn bộ mẫu và thứ tự |
| Mapping | `data/processed_paper_s1/label_mapping.json`; tên → ID 0–27 |
| E gốc | `artifacts/label_embeddings/E2_paper_s1/descriptions_v1.pt` |
| Mô tả | `data/label_descriptions.csv`, phiên bản `descriptions_v1` |
| Nguồn mô tả | `docs/e2_paper_s1/label_description_sources.md` |

Với N mẫu và L nhãn, đầu vào correlation là Y có shape N × L, hữu hạn,
chỉ chứa 0/1, N ≥ 2 và L ≥ 1. Bộ dữ liệu chính có N = 16.531 và L = 28.
ID phải liên tục, tên duy nhất, mỗi vector có đúng L phần tử. Các hàm toán
học hỗ trợ dữ liệu nhỏ để kiểm thử; builder thực nghiệm yêu cầu đúng dữ liệu
và manifest Scenario 1. Không lấy predictions, logits hoặc embedding similarity
làm đầu vào Pearson.

Hai trục của C và các hàng E cùng theo ID trong mapping. Không sắp theo
alphabet; giữ đủ neutral (ID 27). Chỉ dùng nhãn train để ước lượng C; validation
dùng chọn checkpoint/alpha, test chỉ dùng đánh giá sau khi chốt cấu hình.
Kiểm tra checksum các split theo manifest hiện có được phép; không dùng
nội dung hoặc thống kê nhãn validation/test để tạo correlation.

E3 tái sử dụng nguyên artifact E của E2, không mã hóa lại mô tả theo seed train,
không sửa CSV và không lấy E từ checkpoint classifier đã fine-tune. Metadata
nguồn E vẫn có `experiment="E2_paper_s1"`; đó là danh tính artifact nguồn.
Model E3 có danh tính riêng `experiment="E3_paper_s1"`.

## Pearson và chuẩn hóa có dấu

### Pearson gốc C

Tính trên CPU với float64. Đặt:

$$
\mu_i=\frac{1}{N}\sum_{n=1}^{N}Y_{ni},\quad
X_{ni}=Y_{ni}-\mu_i,\quad q_i=\sum_n X_{ni}^2.
$$

$$
C_{ij}=\begin{cases}
\dfrac{\sum_n X_{ni}X_{nj}}{\sqrt{q_iq_j}},&q_i>0\ \text{và}\ q_j>0,\\
0,&\text{còn lại}.
\end{cases}
$$

Đây là Pearson giữa các **cột nhãn**. Trên các cột không hằng, đối chiếu với
`numpy.corrcoef(Y, rowvar=False, dtype=numpy.float64)`; `rowvar=True` tính theo
trục khác. Xem [NumPy 2.0](https://numpy.org/doc/2.0/reference/generated/numpy.corrcoef.html).

Quy trình số học chốt:

1. Từ chối dữ liệu không nhị phân, rỗng, sai shape hoặc có NaN/Inf trước khi tính.
2. Tính X, q và XᵀX bằng float64; chỉ chia ở vị trí có q_i q_j > 0.
3. Nhãn hằng có support bằng 0 hoặc N: đặt toàn bộ hàng/cột C bằng 0 và ghi
   `constant_label_ids`. Đây là quy ước xử lý Pearson không xác định.
4. Nếu phép tính ở cặp nhãn không hằng sinh NaN/Inf, dừng với lỗi; không âm thầm
   thay lỗi số học bất kỳ bằng 0. Clip kết quả hữu hạn vào [-1, 1] để xử lý
   sai số làm tròn, đặt C_ii = 1 cho nhãn không hằng.

Không cộng epsilon vào phương sai, không smoothing, không kiểm định p-value,
không threshold/top-k và không chuyển thành xác suất đồng xuất hiện. Mẫu mà
cả hai nhãn bằng 0 vẫn thuộc N; không lọc riêng các mẫu có nhãn dương.

Pearson C được lưu với đường chéo 1 ở nhãn không hằng, 0 ở nhãn hằng. Đây là
ma trận phục vụ kiểm tra/heatmap; bước truyền thông tin bên dưới dùng ma trận
đã bỏ đường chéo. Support bằng 0 vẫn khiến weighted BCE của trainer hiện tại
từ chối train; quy ước Pearson không thay đổi chính sách pos_weight đó.

### Ma trận signed dùng trong model

Tạo bản sao A từ C rồi đặt đường chéo A bằng 0:

$$
A_{ij}=\begin{cases}C_{ij},&i\ne j,\\0,&i=j,\end{cases}
\qquad r_i=\sum_j|A_{ij}|.
$$

$$
\boxed{\widetilde C_{ij}=\begin{cases}A_{ij}/r_i,&r_i>0,\\0,&r_i=0.\end{cases}}
$$

Chuẩn hóa bằng float64, sau đó cast kết quả sang float32 để dùng trong model.
Không chuẩn hóa lại sau cast, không cộng identity/self-loop và không chia
cho tổng có dấu. Không dùng trị tuyệt đối của C làm trọng số truyền thông tin;
trị tuyệt đối chỉ dùng ở mẫu số. Hàng toàn 0 giữ nguyên.

Các bất biến: C đối xứng trong sai số số học, |C_ij| ≤ 1; đường chéo
\(\widetilde C\) bằng 0; tổng trị tuyệt đối mỗi hàng của \(\widetilde C\)
bằng 1 hoặc 0 trong sai số float32. Chuẩn hóa hàng có thể làm
\(\widetilde C\) không đối xứng. Mức so sánh chốt cho kiểm thử/loader:
float64 `rtol=1e-10, atol=1e-12`; float32 `rtol=1e-5, atol=1e-6`.

## Giao ước artifact correlation

Đường dẫn mặc định:
`artifacts/label_correlations/E3_paper_s1/pearson_train_v1.pt`.
Builder chỉ đọc nhãn train/mapping để tính ma trận; artifact này dùng chung
cho mọi alpha/seed. Nó độc lập với artifact E, không chứa E' phụ thuộc alpha.

Payload là dict tương thích `torch.load(..., map_location="cpu", weights_only=True)`:

| Khóa | Nội dung bắt buộc |
| --- | --- |
| `pearson` | CPU tensor float64 L × L: C theo phần Pearson gốc |
| `normalized` | CPU tensor float32 L × L: \(\widetilde C\) theo phần chuẩn hóa có dấu |
| `label_mapping` | Dict tên → ID, trùng mapping dữ liệu và E |
| `label_names` | List tên theo ID tăng dần |
| `support` | List L số nguyên dương hoặc 0, đúng số lần nhãn bằng 1 trong train |
| `metadata` | Dict thông tin phiên bản, phép tính và nguồn bên dưới |

Metadata bắt buộc: `format_version=1`, `experiment="E3_paper_s1"`,
`correlation_version="pearson_train_v1"`, `computed_on="train"`,
`method="pearson_centered_float64"`, `normalization="signed_row_l1_zero_diagonal"`,
`constant_policy="zero_rows_and_columns"`, `num_samples`, `num_labels`,
`constant_label_ids`, `zero_row_ids`, `reference_revision`, `created_at_utc`,
`numpy_version`, `torch_version`, `train_sha256`, `mapping_sha256`,
`manifest_sha256`, `sources_sha256`, `pearson_sha256`, `normalized_sha256`
và `code_sha256` của module/builder tại lúc sinh artifact.

Các danh sách ID tăng dần. Hash tensor dùng byte của CPU tensor contiguous
đúng dtype, theo helper `tensor_sha256` hiện có; metadata shape/dtype được
kiểm tra riêng. Hash file dùng SHA256 byte gốc. Không lưu hash toàn bộ .pt
vào chính payload; hash file đó nằm ở provenance của run.

Loader đối chiếu mapping, version, dtype/shape, tensor hash, các bất biến Pearson,
support/constant IDs, và tái tính chuẩn hóa từ `pearson`. Khi train còn có
train/mapping/manifest nguồn, so hash với dữ liệu thực dùng. Khi evaluate,
so với manifest/provenance đã lưu; không xây lại C từ nhãn test.

CSV/heatmap là đầu ra phụ, có tên nhãn rõ ràng ở hai trục; model luôn đọc
.pt đã xác minh. Heatmap Pearson dùng C; nếu vẽ normalized phải ghi rõ đó
là trọng số đã chuẩn hóa. Không sửa CSV bằng tay để đổi ma trận model.
