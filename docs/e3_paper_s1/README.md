# E3_paper_s1 — Đặc tả Correlation-enhanced Label-Semantic Head

**Cập nhật 15/12/2026:** triển khai v2 và cách chạy mới ở
[v2.md](v2.md), [config v2](../../configs/e3_v2_paper_s1.json) và
[notebook v2](../../notebooks/03c_training_correlation_v2_paper_s1.ipynb).
Notebook 03c gốc đã hoàn tất bốn alpha trên Kaggle: Macro-F1 validation lần
lượt 0,619336 / 0,613765 / 0,614072 / 0,616498 tại alpha 0 / 0,1 / 0,3 / 0,5;
chọn alpha 0, chưa đánh giá test. Giữ nguyên notebook có output đó.
Phần còn lại của tài liệu này lưu **đặc tả và trạng thái lịch sử v1**;
các câu “chưa chạy GPU”, “chưa có kết quả” bên dưới mô tả ngày lập v1.
Config `e3_paper_s1.json` và alpha runner cũ vẫn dùng công thức v1.

Ngày lập: 14/12/2026. Phiên bản thiết kế: **1**.

Trạng thái: **đã hoàn thành bước 1–8 và notebook điều phối bước 9**: đặc tả, module/test correlation,
script sinh artifact chính thức từ train, model/head E3 cùng kiểm thử và
[config E3](../../configs/e3_paper_s1.json), tích hợp pipeline train/evaluate
chung và hai điểm chạy E3. Artifact đã nạp lại và CSV đã đối chiếu; các cặp
nổi bật đã được [rà soát](correlation_review.md). Kiểm thử tích hợp dùng
XLM-R nhỏ local và smoke một batch bằng ViSoBERT thật đã qua ở α = 0 và 0,1.
[Notebook E3](../../notebooks/03c_training_correlation_paper_s1.ipynb) đã có,
mặc định seed 42 và lưới alpha 0/0,1/0,3/0,5. Chưa chạy khảo sát đầy đủ trên
GPU Kaggle; các lượt khảo sát trong kiểm thử dùng model nhỏ, không phải
kết quả thực nghiệm để chọn alpha.
Nguồn nghiên cứu và quyết định thiết kế ở [sources.md](sources.md).

## 1. Mục tiêu, nguồn và phạm vi

Câu hỏi thực nghiệm: bổ sung tương quan nhãn train vào biểu diễn nhãn có
cải thiện validation Macro-F1 so với E2 trên cùng pipeline Scenario 1 không?
Micro-F1, precision/recall, subset accuracy, Hamming loss và F1 từng nhãn là
các chỉ số đối chiếu bổ sung; không giả định mọi chỉ số đều tăng.

E3 giữ cấu trúc E2 và thay biểu diễn nhãn bằng:

$$
\boxed{E'=E+\alpha\widetilde C E.}
$$

[Proposal của nhóm, mục 4.3](https://github.com/hnguyen-beo/ViGoEmotions-Classification/blob/316ef16d76e72364bbba2758a41f09c486c85d86/README.md#43-e3--correlation-enhanced-label-semantic-head)
là nguồn trực tiếp của công thức này. Việc xử lý số học, schema artifact và
lưới alpha trong tài liệu là quyết định triển khai phiên bản 1 của nhóm.

[Gaonkar et al., ACL 2020, mục 3–4](https://aclanthology.org/2020.acl-main.426.pdf)
cung cấp động lực kết hợp ngữ nghĩa với quan hệ nhãn. Paper dùng tương quan
học được trên logits và loss bổ sung; E3 ở đây là thiết kế điều chỉnh của
nhóm, không tái lập kiến trúc đó. Xem phân định nguồn tại [sources.md](sources.md).

Phạm vi v1: Pearson tĩnh có dấu, một bước residual trên E, cosine head và
weighted BCE hiện có. Không thêm GNN, loss tương quan, trộn logits, alpha
được học, cạnh phụ thuộc văn bản, threshold tuning hoặc hậu xử lý neutral.

## 2. Đầu vào và thứ tự nhãn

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

## 3. Pearson và chuẩn hóa có dấu

### 3.1. Pearson gốc C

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

### 3.2. Ma trận dùng trong model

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

## 4. Kiến trúc và tham số

Với một batch văn bản đã xử lý, kế thừa encoder và dropout của E2:

$$
H=\operatorname{Dropout}_{0.2}\left(
\operatorname{pooler\_output}(\operatorname{ViSoBERT}_{\theta}(x))\right)
\in\mathbb R^{B\times d}.
$$

E có L hàng, mỗi hàng là embedding mô tả đã mã hóa bằng pretrained ViSoBERT
ở chế độ eval với seed tạo embedding 42. Artifact hiện tại có d = 768;
code vẫn lấy d từ metadata và đối chiếu encoder.config.hidden_size.

$$
E'=E+\alpha(\widetilde C E),\quad
T=\operatorname{normalize}_{L2}(HW_h^\top),\quad
Q=\operatorname{normalize}_{L2}(E'W_e^\top).
$$

$$
\boxed{Z=\exp(a)\,TQ^\top+b,\qquad P=\sigma(Z),\qquad
\widehat Y_{ni}=\mathbb 1[P_{ni}\geq0.5].}
$$

Chuẩn hóa L2 từng hàng sau phép chiếu, `eps=1e-12`, đúng E2. Hai linear
không bias; k = d ở v1; a khởi tạo log(10), b khởi tạo 0. Không chuẩn hóa E
trước residual, không phi tuyến hoặc dropout bổ sung trên E', không áp dụng
sigmoid trước loss. Logits, loss và scale phải hữu hạn; scale phải dương.

| Thành phần | Shape | Trạng thái |
| --- | --- | --- |
| Encoder văn bản θ | Như E2 | Fine-tune độc lập từ pretrained cho mỗi run |
| E gốc | L × d, float32 | Persistent buffer `head.label_embeddings` |
| \(\widetilde C\) | L × L, float32 | Persistent buffer `head.label_correlation` |
| α | Scalar float32 | Persistent buffer `head.correlation_alpha`, không gradient |
| E' | L × d, float32 | Tính từ các buffer trong forward, không lưu thành parameter |
| W_h, W_e | Mỗi ma trận k × d | Được học, khởi tạo mặc định linear như E2 |
| a, b | Scalar và L chiều | Được học như E2 |

Alpha trong config/provenance giữ giá trị số gốc; kiểm tra buffer alpha bằng
giá trị config đã cast float32. Các buffer không có gradient và không nằm
trong optimizer. Tổng số tham số học được phải bằng E2 với cùng d/k.
W_e vẫn nhận gradient qua E'; không cache hoặc detach kết quả W_e E'.

Model giữ giao diện `forward(input_ids, attention_mask)` → logits B × L.
Nạp/kiểm tra artifact trước khi tải backbone; khởi tạo encoder trước head như
E2. Bước correlation không tiêu thụ RNG. Không thay đổi thứ tự khởi tạo tham
số của E2 chỉ để thêm buffer.

Khi α = 0, dùng trực tiếp E gốc trong head. E3 phải khớp E2 ở chế độ eval
với cùng trọng số/batch trong sai số float32; không mặc định hai lượt train
GPU độc lập sẽ trùng từng bit. Nếu E' có vector 0 hoặc NaN/Inf, dừng với lỗi
trước train; không đổi alpha hay sửa embedding tự động.

## 5. Protocol giữ nguyên E1/E2 hiện tại

Nguồn ưu tiên cho protocol là [config E1](../../configs/e1_paper_s1.json),
[config E2](../../configs/e2_paper_s1.json), [đặc tả E2](../e2_paper_s1/README.md)
và [trainer hiện tại](../../src/vigoemotions_classifications/paper_s1/trainer.py).
Không lấy mặc định threshold/early stopping trong proposal cũ để thay bảng này.

| Thành phần | E3 v1 |
| --- | --- |
| Backbone | `uitnlp/visobert` |
| Model/tokenizer revision | `196a62afad9cbe4f52a54aabad828b13f0eec59a` |
| Reference revision dữ liệu | `09b082d829920d08ab3c24535fbc730a5f377a14` |
| Train / validation / test | 16.531 / 2.066 / 2.067; cùng manifest E1/E2, giữ mẫu/ID/split |
| Tiền xử lý | Scenario 1 + PyVi, đọc `model_text` đã chuẩn bị |
| Tokenizer / padding / max length | Slow `use_fast=False` / `max_length` / 200 |
| Số nhãn / projection_dim | 28 / null trong config, resolve thành d |
| Pooling / head dropout | `pooler_output` / 0,2 |
| Hidden / attention dropout | 0,1 / 0,1 |
| Initial scale | 10,0; học log_scale như E2 |
| Seed lượt đầu / num_workers | 42 / 2; ghi nhận nếu override num_workers |
| Batch size / epoch | 32 / đủ 12, không early stopping |
| Loss | BCEWithLogitsLoss, reduction mean; pos_weight_i = (N − n_i) / n_i, chỉ từ train |
| Dtype | Model/E/correlation buffer float32; labels/pos_weight float64 |
| Optimizer | AdamW trên model.parameters(), LR 5e-5, weight decay 0,01; cùng cách nhóm tham số E2 |
| Scheduler / clipping | Linear, warmup một epoch rồi decay về 0 / norm 1,0 |
| Checkpoint | Validation Macro-F1 cao nhất; hòa thì giữ epoch trước |
| Threshold | 0,5 cố định ở validation/test, không tìm ngưỡng |
| Môi trường | Python 3.11 mặc định, dùng pyproject.toml + uv.lock chung |

Không warm-start từ checkpoint E1/E2, không loại trùng lại, không đổi weighted
BCE, không ép neutral loại trừ nhãn khác. Encoder tạo E không tham gia train.
Không cần dependency mới cho Pearson/residual; môi trường đã có NumPy/PyTorch.

## 6. Alpha và lựa chọn thực nghiệm

V1 chốt miền α hữu hạn trong [0, 1], không nhận boolean. Alpha là siêu tham
số cố định, không phải nn.Parameter. Lưới khảo sát đầu: **[0.0, 0.1, 0.3, 0.5]**,
seed 42, mỗi run đủ 12 epoch. Đây là lựa chọn ngân sách của nhóm, không phải
giá trị tối ưu do paper xác nhận. Alpha = 0 là đối chứng tương đương E2.

Chạy smoke test α = 0 rồi α = 0,1 trước các lượt đầy đủ. Mỗi lượt đầy đủ
reset seed, model và optimizer, dùng cùng E/correlation/data, không tiếp tục
checkpoint giữa các alpha. Tên run gồm alpha, seed và timestamp.

Trong từng run chọn epoch theo validation Macro-F1; giữa các run seed 42
chọn alpha có validation Macro-F1 cao nhất của checkpoint đã chọn. So số
đầy đủ trong JSON, không so số đã làm tròn; nếu bằng nhau chọn alpha nhỏ hơn.
Giữ và báo cáo mọi alpha, kể cả khi alpha = 0 tốt nhất. Không dùng test để
quyết định thêm/bớt alpha hoặc thay seed.

Nếu chỉ đủ một lượt alpha > 0, chạy α = 0,1 và báo đó là cấu hình cố định
chưa khảo sát đủ lưới, không gọi là alpha tối ưu. Nếu bổ sung nhiều seed,
chốt trước cùng danh sách seed cho E1/E2/E3, giữ alpha đã chọn và báo trung
bình/độ lệch chuẩn; không chọn seed tốt nhất để đại diện.

## 7. Giao ước artifact và config cho bước triển khai

### 7.1. Artifact correlation

Đường dẫn mặc định dự kiến:
`artifacts/label_correlations/E3_paper_s1/pearson_train_v1.pt`.
Builder chỉ đọc nhãn train/mapping để tính ma trận; artifact này dùng chung
cho mọi alpha/seed. Nó độc lập với artifact E, không chứa E' phụ thuộc alpha.

Payload là dict tương thích `torch.load(..., map_location="cpu", weights_only=True)`:

| Khóa | Nội dung bắt buộc |
| --- | --- |
| `pearson` | CPU tensor float64 L × L: C theo mục 3.1 |
| `normalized` | CPU tensor float32 L × L: \(\widetilde C\) theo mục 3.2 |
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

Loader đối chiếu mapping, version, dtype/shape, tensor hash, bất biến mục 3,
support/constant IDs, và tái tính chuẩn hóa từ `pearson`. Khi train còn có
train/mapping/manifest nguồn, so hash với dữ liệu thực dùng. Khi evaluate,
so với manifest/provenance đã lưu; không xây lại C từ nhãn test.

CSV/heatmap là đầu ra phụ, có tên nhãn rõ ràng ở hai trục; model luôn đọc
.pt đã xác minh. Heatmap Pearson dùng C; nếu vẽ normalized phải ghi rõ đó
là trọng số đã chuẩn hóa. Không sửa CSV bằng tay để đổi ma trận model.

### 7.2. Các trường cấu hình E3

Đã tạo [configs/e3_paper_s1.json](../../configs/e3_paper_s1.json) từ
[config E2](../../configs/e2_paper_s1.json). Mọi trường của E2 được giữ nguyên
giá trị và kiểu dữ liệu, ngoại trừ `experiment` và `model_type`; bổ sung đúng
bốn trường `correlation_*`. JSON dưới đây liệt kê riêng sáu khác biệt:

```json
{
  "experiment": "E3_paper_s1",
  "model_type": "correlation_semantic",
  "correlation_path": "artifacts/label_correlations/E3_paper_s1/pearson_train_v1.pt",
  "correlation_version": "pearson_train_v1",
  "correlation_alpha": 0.1,
  "correlation_sources_path": "docs/e3_paper_s1/sources.md"
}
```

| Trường | Giải thích khác biệt so với E2 |
| --- | --- |
| `experiment` | Đổi `E2_paper_s1` thành `E3_paper_s1` để nhận diện thí nghiệm và provenance riêng; E nguồn vẫn thuộc E2. |
| `model_type` | Đổi `label_semantic` thành `correlation_semantic`, chọn head tính E' trước phép chiếu nhãn. |
| `correlation_path` | Thêm artifact Pearson từ train đã chốt; model dùng tensor `normalized` làm C̃, cùng thứ tự ID với E. |
| `correlation_version` | Ghim `pearson_train_v1` để loader kiểm tra đúng phiên bản công thức và artifact. |
| `correlation_alpha` | Chọn 0,1 cho cấu hình đầu tiên có correlation; cố định mỗi run, không học bằng gradient, chưa phải alpha tối ưu. Lưới khảo sát và cách chọn bằng validation giữ theo mục 6. |
| `correlation_sources_path` | Thêm nguồn thiết kế correlation để xác minh hash và lưu provenance độc lập với nguồn mô tả nhãn. |

Các thiết lập chung khớp E2: backbone/revision, reference revision dữ liệu,
28 nhãn, seed 42, max length 200, batch size 32, đủ 12 epoch, LR 5e-5,
weight decay 0,01, mọi dropout, warmup một epoch, clipping 1,0, threshold 0,5,
num_workers 2, projection_dim null và initial_scale 10,0. Dữ liệu, mapping,
manifest, tiền xử lý, weighted BCE, scheduler, chọn checkpoint và metrics
tiếp tục theo pipeline chung ở mục 2 và 5; config không thêm override các
thiết lập đó.

Giữ `embeddings_path`, `descriptions_path`, `descriptions_version` và
`sources_path` của config E2. `sources_path` vẫn chỉ nguồn mô tả nhãn E2;
`correlation_sources_path` là nguồn thiết kế correlation, không thay lẫn nhau.
Config này đã được nối với dispatch/trainer qua hai điểm chạy
`scripts/train_e3_paper_s1.py` và `scripts/evaluate_e3_paper_s1.py`.

### 7.3. Lưu run và khôi phục

Trainer tiếp tục lưu các artifact E2: checkpoint, config nguồn/resolved,
mapping, manifest, pos_weight, thresholds, history, predictions/metrics,
embedding provenance, code/environment/runtime. Bổ sung bản sao
`label_correlation.pt`, `correlation_sources.md`, `correlation_provenance.json`.
Run config đổi các đường dẫn đầu vào thành đường dẫn tương đối trong run.

CLI kiểm tra hash artifact correlation với train, mapping, manifest và nguồn
thiết kế trước khi tạo loader/tải backbone. Dataset giữ `source_path` để
`fit` kiểm tra lại đúng file train mà loader đang dùng, kể cả khi gọi trực
tiếp từ Python. E3 yêu cầu `data_manifest` và đối chiếu số mẫu/support của
loader với artifact; mọi kiểm tra nguồn ban đầu hoàn tất trước khi tạo run.

Provenance correlation ghi hash artifact, metadata, alpha gốc và float32,
đường dẫn nguồn và đường dẫn trong run. Ghi hash thiết kế README vào metadata
run khi train để truy vết đặc tả đã áp dụng. Trước lưu checkpoint và sau nạp,
xác minh E, normalized và alpha không đổi. Giữ kiểm tra hash E gốc hiện có;
không thay E gốc bằng E' để vượt qua kiểm tra artifact E2.

Evaluator nạp artifact đã copy và state_dict, kiểm tra cả ba buffer theo
provenance/config rồi mới dự đoán test. Không cần đường dẫn artifact gốc
hay mã hóa lại mô tả/tính lại Pearson. Vẫn cần thư mục dữ liệu Scenario 1
cùng manifest để `verify_data` đối chiếu checksum các split và pretrained
backbone/tokenizer hoặc cache theo revision; chỉ tạo loader cho test.
Run di chuyển thư mục phải dùng được như E2. Không tái sử dụng thư mục
run/test đã có kết quả.

## 8. Module, kiểm thử và builder đã triển khai

Module [correlation.py](../../src/vigoemotions_classifications/paper_s1/correlation.py)
chỉ phụ thuộc NumPy/PyTorch và helper mapping, không tải model/tokenizer.

| Hàm hiện có | Đầu vào và kết quả |
| --- | --- |
| `compute_pearson(labels)` | Nhãn N × L dạng list/NumPy/tensor → CPU tensor float64 L × L |
| `normalize_signed_rows(matrix)` | Pearson → CPU tensor float32 L × L, bỏ diagonal, giữ dấu |
| `build_correlation_artifact(...)` | Đọc train/mapping/manifest/sources, kiểm tra nguồn, trả payload trong bộ nhớ |
| `validate_correlation_artifact(artifact, mapping=..., ...)` | Kiểm tra mapping, ma trận, metadata/hash và các source path được cung cấp |
| `save_label_correlation(artifact, path, mapping=...)` | Lưu payload đã xác minh, từ chối ghi đè |
| `load_label_correlation(path, mapping=..., ...)` | Nạp weights_only trên CPU, kiểm tra artifact và nguồn được cung cấp |

Builder mặc định đọc các đường dẫn mục 2 và không tự lưu file. Có thể truyền
`train_path`, `mapping_path`, `manifest_path`, `sources_path` để dùng dữ liệu
khác đã có manifest hợp lệ. Nó hỗ trợ fixture nhỏ cho kiểm thử; script thực
nghiệm ở bước 4 kiểm tra thêm số mẫu/nhãn chính thức. `code_paths` nhận
đường dẫn script gọi để ghi thêm code hash khi script đó được triển khai.

Validator/loader nhận `config` tùy chọn để đối chiếu `num_labels`,
`reference_revision`, `correlation_version`. Khi train, truyền cả `train_path`,
`mapping_path`, `manifest_path`, `sources_path` để đối chiếu hash nguồn. Khi
khôi phục run, không cần train gốc; dùng manifest/sources trong run và
`artifact_sha256` của provenance ở loader để kiểm tra hash toàn bộ file.
Không coi việc bỏ qua source path là đã xác minh file nguồn trên máy hiện tại.

Kiểm tra trực tiếp ngày 14/12/2026: đủ 16.531 mẫu train, hai ma trận 28 × 28,
đúng mapping từ amusement (0) đến neutral (27), hữu hạn; không có nhãn hằng
hoặc hàng normalized toàn 0. Sai số lớn nhất so với NumPy Pearson khoảng
6,16e-14; sai số tổng trị tuyệt đối hàng normalized khoảng 1,19e-7. Lưu/nạp
bitwise bằng file tạm, kiểm tra dữ liệu lỗi/mapping đảo/hash sai và từ chối
ghi đè đã qua. Artifact tạm được dọn sau kiểm tra, không lưu vào thư mục
artifact chính thức. Bộ 35 test E1/E2 hiện có cũng qua ở bước 2.

Bước 3 đã bổ sung
[tests/test_label_correlation_paper_s1.py](../../tests/test_label_correlation_paper_s1.py)
với **23 test**, dùng dữ liệu tổng hợp và thư mục tạm, không cần dataset thật,
GPU hoặc mạng. Các kết quả biết trước gồm Pearson ±1, ±1/√3, tương quan 0,
nhãn hằng 0/1; chuẩn hóa giữ dấu, hàng toàn 0 và mẫu số L1 khi tổng có dấu
bằng 0. Có kiểm tra rõ ma trận normalized không đối xứng vẫn hợp lệ và
lưu/nạp được, cùng mapping đảo ID, checksum sai và nguồn thay đổi.

Chạy riêng bộ test correlation từ thư mục gốc repo:

```bash
PYTHONPATH=src uv run --locked python -B -m unittest discover -s tests -p test_label_correlation_paper_s1.py -v
```

Nếu môi trường `.venv` đã cài dependencies, có thể thay
`uv run --locked python` bằng `.venv/bin/python`. Bộ test riêng đã qua ngày
14/12/2026; toàn bộ 58 test đã qua (35 E1/E2 + 23 correlation).

### Sinh artifact chính thức từ train

[scripts/build_label_correlation_paper_s1.py](../../scripts/build_label_correlation_paper_s1.py)
gọi module correlation, yêu cầu đủ 16.531 mẫu và đúng 28 tên nhãn theo ID
Scenario 1. Script chỉ đọc train/mapping/manifest/sources cùng file code để
truy nguồn, không đọc nhãn validation/test và không tải model. Rà soát cặp
dùng nhãn train để tính support và số mẫu đồng xuất hiện; mỗi cặp i < j được
đếm một lần. Không dùng chẩn đoán này để sửa C hoặc bỏ cạnh.

Chạy từ thư mục gốc repo:

```bash
uv run --locked python -B scripts/build_label_correlation_paper_s1.py
```

Có thể dùng `.venv/bin/python` thay `uv run --locked python` nếu môi trường
đã cài đủ dependencies. Xem `--help`; các tùy chọn gồm `--train-path`,
`--mapping-path`, `--manifest-path`, `--sources-path`, `--output-path`,
`--top-k` (mặc định 10) và `--num-threads` (mặc định 4). Đường dẫn đầu ra phải
kết thúc bằng `.pt`; các file phụ cùng thư mục và cùng stem.

Đã chạy ngày 14/12/2026, đầu ra mặc định trong
`artifacts/label_correlations/E3_paper_s1/`:

| File | Nội dung |
| --- | --- |
| `pearson_train_v1.pt` | C float64, C̃ float32, mapping/support và metadata nguồn |
| `pearson_train_v1.csv` | C, tên nhãn trên hai trục, đủ độ chính xác để nạp lại |
| `pearson_train_v1.normalized.csv` | C̃, cùng thứ tự nhãn; có thể không đối xứng |
| `pearson_train_v1.png` | Heatmap Pearson gốc, che diagonal, thang màu đối xứng quanh 0 |
| `pearson_train_v1.pairs.csv` | Đủ 378 cặp: Pearson, support, đồng xuất hiện và hai trọng số normalized |
| `pearson_train_v1.summary.json` | Hash đầu ra, metadata, top cặp dương/âm và trạng thái xác minh |

Script ghi vào thư mục tạm trong thư mục đích, nạp `.pt` bằng weights_only
và đối chiếu bitwise, kiểm tra CSV roundtrip rồi mới công bố các file hoàn
chỉnh. Nếu bất kỳ file đích nào đã tồn tại, script từ chối ghi đè; chọn
`--output-path` khác để chạy lại. Các artifact nằm trong thư mục gitignored;
script và tài liệu rà soát là phần mã nguồn để tái tạo/chia sẻ kết quả.

Xem [correlation_review.md](correlation_review.md) để biết fingerprint của
artifact đã chạy, các cặp nổi bật và kiểm tra neutral trên train.

Các file, trạng thái và trách nhiệm:

| File dự kiến hoặc cần mở rộng | Trách nhiệm |
| --- | --- |
| `paper_s1/correlation.py` trong package | Đã có: tính, chuẩn hóa, lưu/nạp, validate C theo đặc tả |
| `scripts/build_label_correlation_paper_s1.py` | Đã có và đã chạy: artifact, CSV/heatmap, chẩn đoán cặp và xác minh sau lưu |
| `paper_s1/correlation_semantic.py` trong package | Đã có: model/head E3, buffer riêng, cùng giao diện E2 |
| `configs/e3_paper_s1.json` | Đã có: giữ nguyên protocol E2, sáu khác biệt được giải thích ở mục 7.2 |
| `paper_s1/model.py`, `paper_s1/trainer.py` | Đã có: dispatch E3, kiểm tra nguồn, provenance và khôi phục portable run |
| Train/evaluate entry points dùng chung | Đã có: nhận E3 qua wrapper, E1/E2 giữ giao diện cũ |
| `scripts/train_e3_paper_s1.py`, `scripts/evaluate_e3_paper_s1.py` | Đã có: điểm chạy E3 qua pipeline chung |
| `notebooks/03c_training_correlation_paper_s1.ipynb` | Đã có: điều phối Kaggle, seed 42/lưới alpha, validation selection, output chỉ gồm kết quả mới |
| `scripts/run_e3_sweep_paper_s1.py`, `paper_s1/sweep.py` | Điều phối prepare/train/evaluate, chọn alpha và xuất/khôi phục run; giúp notebook gọn như E2 |
| `tests/test_label_correlation_paper_s1.py` | Đã có: 23 test toán correlation, artifact, mapping và nguồn |
| `tests/test_correlation_semantic_paper_s1.py` | Đã có: 12 test công thức residual, alpha = 0 khớp E2, gradient/buffer, RNG và state_dict |
| `tests/test_e3_training_paper_s1.py` | Đã có: 12 test tích hợp train ngắn, checkpoint/logits, provenance, phát hiện sửa buffer, portable evaluate và script E1/E2/E3 |
| `tests/test_e3_notebook_paper_s1.py` | Đã có: 6 test notebook sạch/metadata, bốn alpha, validation selection, xuất không trùng Git, khôi phục và phát hiện hash sai |

Toàn bộ **82 test** đã qua sau bước 8 (35 E1/E2, 23 correlation, 12 head/model
E3 và 12 tích hợp). Các lượt train/evaluate trong kiểm thử dùng dữ liệu tạm,
tokenizer fixture và encoder XLM-R nhỏ local. Kiểm thử đã xác nhận các tiêu
chí sau:

- Pearson khớp NumPy ở nhãn không hằng; nhận đúng dấu với dữ liệu biết trước;
  xử lý nhãn hằng, hàng toàn 0, L = 1 và N < 2 theo mục 2–3.
- Chuẩn hóa giữ dấu, bỏ diagonal, đúng tổng trị tuyệt đối; phát hiện dữ liệu,
  mapping, hash hoặc artifact sai trước khi train.
- Alpha = 0 khớp logits E2 cùng trọng số ở eval; kiểm tra thêm công thức
  residual với ma trận nhỏ và alpha > 0.
- Encoder, hai phép chiếu, scale/bias có gradient; ba buffer không đổi sau
  optimizer step; số tham số học được bằng E2.
- Lưu/nạp và chuyển run sang thư mục khác vẫn khôi phục logits; artifact hoặc
  checkpoint bị sửa buffer phải bị từ chối, không âm thầm ghi đè khi load.
- Train hai epoch trên fixture thực sự cập nhật encoder và toàn bộ head;
  checkpoint được chọn theo validation khôi phục logits/probabilities trùng
  bitwise. Chuyển cả run và dữ liệu, đổi thư mục làm việc, xóa E/correlation,
  CSV, nguồn và config đầu vào ban đầu vẫn dự đoán được bằng các bản sao
  trong run và thư mục dữ liệu mới; không mã hóa mô tả hoặc tính lại Pearson.
- Smoke test chỉ tạo loader train, training không đánh giá test; các điểm
  chạy smoke/train/evaluate E1/E2/E3 vẫn qua pipeline chung với fixture.

### Kết quả kiểm tra tích hợp và smoke ViSoBERT thật — bước 8

Đã chạy offline từ cache trên CPU, 4 thread, seed 42, backbone
`uitnlp/visobert` đúng revision
`196a62afad9cbe4f52a54aabad828b13f0eec59a`, dữ liệu train chính thức,
batch size 2, max length 200, đủ 28 nhãn. Mỗi lệnh dùng một model mới và
chạy đúng một batch forward/backward qua weighted BCE, clipping và bước
optimizer/scheduler của pipeline chung:

| Alpha | Loss một batch | Exit code |
| --- | ---: | ---: |
| 0 | 1,207624 | 0 |
| 0,1 | 1,202731 | 0 |

Cả hai loss đều hữu hạn; smoke chỉ tạo loader train và không tạo artifact
run hoặc dự đoán validation/test. Đây là kiểm tra vận hành, chưa phải kết
quả training đầy đủ hoặc căn cứ chọn alpha. ViSoBERT pretrained thiếu
`pooler.dense.weight/bias`, nên Transformers khởi tạo pooler mới; hành vi
này đúng cấu trúc E1/E2 và được cố định bằng seed trước khi khởi tạo head.

Lệnh đã chạy cho mỗi giá trị alpha ở bảng (thay `0.1` bằng `0` cho lượt đối
chứng):

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false .venv/bin/python -B scripts/train_e3_paper_s1.py --smoke-test --device cpu --local-files-only --alpha 0.1
```

Lệnh thực tế, loss, thời gian, stdout/stderr, môi trường và hash các đầu vào
được lưu tại [integration_verification.json](integration_verification.json).

### Chạy E3 qua pipeline chung

Chạy từ thư mục gốc repo, sau khi có dữ liệu, E và correlation ở mục 2.
Smoke không tạo run; thêm `--local-files-only` nếu backbone/tokenizer đã
có đầy đủ trong cache:

```bash
uv run --locked python -B scripts/train_e3_paper_s1.py --smoke-test --alpha 0
uv run --locked python -B scripts/train_e3_paper_s1.py --smoke-test --alpha 0.1
uv run --locked python -B scripts/train_e3_paper_s1.py --alpha 0.1 --seed 42
```

Run mặc định có tên `alpha_0.1_seed_42_<UTC timestamp>` trong
`artifacts/experiments/E3_paper_s1/`. CLI giữ tùy chọn chung E2, bổ sung
`--correlation-path`, `--correlation-sources-path`, `--alpha` (cũng nhận
`--correlation-alpha`). Version được ghim trong config. `source_config.json`
giữ config đầu vào; `config.json` ghi alpha đã override và đường dẫn bản sao
trong run. Đánh giá riêng sau khi chốt checkpoint/alpha theo mục 6:

```bash
uv run --locked python -B scripts/evaluate_e3_paper_s1.py --run-dir artifacts/experiments/E3_paper_s1/<run_name>
```

Thay `<run_name>` bằng tên run thực tế. Kết quả test mặc định nằm trong
`<run_dir>/test_evaluation/`; `checkpoint.json` ghi cả hash E, hash artifact
correlation, hash normalized và alpha. E1/E2 tiếp tục dùng các điểm chạy cũ.

Chạy toàn bộ kiểm thử:

```bash
PYTHONPATH=src uv run --locked python -B -m unittest discover -s tests -p 'test_*paper_s1.py' -v
```

### Notebook Kaggle và khảo sát alpha — bước 9

[03c_training_correlation_paper_s1.ipynb](../../notebooks/03c_training_correlation_paper_s1.ipynb)
dựa trên notebook E2, giữ dataset
[hgnyune/vigoemotions](https://www.kaggle.com/datasets/hgnyune/vigoemotions),
metadata datasetVersion `24020004` và mount mặc định
`/kaggle/input/datasets/hgnyune/vigoemotions`. Có fallback mount Kaggle cũ
`/kaggle/input/vigoemotions`. Dataset phải chứa năm file processed và
`descriptions_v1.pt` như E2; kiểm tra hash E với report đã chốt trong repo.
Bật GPU T4 và Internet. `REPO_REF` phải trỏ tới branch/tag/commit đã chứa các
file E3; notebook ghi lại commit thực tế trước khi chạy và không đổi source
giữa các alpha. Notebook chưa có output/thời gian thực thi lưu sẵn.

Notebook đã được rút về **13 cell, 91 dòng code**, cùng sáu mục như E1/E2:
cấu hình, lấy source/cài môi trường, chuẩn bị correlation/GPU, huấn luyện,
kết quả validation và test tùy chọn. Các hàm hỗ trợ dài, audit trùng lặp,
cell smoke và cell kiểm tra output riêng đã được bỏ khỏi notebook. Các
kiểm tra artifact/provenance cần thiết vẫn do pipeline train/evaluate chung
thực hiện; kết quả smoke ViSoBERT thật ở bước 8 giữ nguyên.

Môi trường Python 3.11 dùng `uv sync --locked` như E2. Notebook gọi
`scripts/run_e3_sweep_paper_s1.py` với ba chế độ `prepare`, `train`,
`evaluate`; logic điều phối nằm trong `paper_s1/sweep.py`. Chế độ prepare
gọi builder correlation một lần từ train, dùng chung artifact đó và E cho
mọi alpha, kiểm tra GPU và E như notebook E2. Mặc định chạy đủ
`ALPHAS = (0.0, 0.1, 0.3, 0.5)`, seed 42, mỗi run là một subprocess mới
với protocol E2. Nếu giảm lưới, selection ghi `full_grid_completed=false`;
không gọi cấu hình được chọn là tối ưu cho cả lưới.

Run đầy đủ nằm trong `/tmp/E3_paper_s1_workspace/<sweep>/runs/`, source,
venv/cache và correlation dùng chung cũng ở `/tmp`. Mỗi run hoàn tất được
pipeline chung lưu checkpoint theo validation Macro-F1, predictions,
config và provenance rồi được script điều phối xuất ngay vào:

```text
/kaggle/working/artifacts/experiments/E3_paper_s1/<sweep>/
  input_verification.json
  sweep_manifest.json
  alpha_results.json
  alpha_results.csv
  alpha_comparison.png
  selection.json
  logs/
  runs/alpha_<alpha>_seed_42/
    best_model.pt
    config.json
    history.json
    validation_predictions.jsonl
    validation_metrics.json
    per_label_validation_metrics.json
    embedding_provenance.json
    correlation_provenance.json
    label_embeddings.pt
    label_correlation.pt
    export_manifest.json
    ... các kết quả môi trường/manifest/pos_weight/threshold mới sinh ...
```

Để đáp ứng yêu cầu output không chứa file đã có trên repo, exporter lập
chỉ mục SHA256 của các file Git. File trong run trùng nội dung với một file
Git (CSV mô tả, tài liệu nguồn, source config, pyproject/lockfile…) được thay
bằng tham chiếu `repository_files` trong `export_manifest.json`; không chép
source/venv/cache hoặc tạo archive chứa repo. File kết quả mới có hash và
kích thước riêng trong `files`. Checkpoint, resolved config, predictions,
history và provenance được giữ cho mọi alpha. Phần xuất/khôi phục nằm
trong script điều phối, notebook không còn cell kiểm tra Output riêng.

Bản xuất cần được lắp lại trước khi dùng evaluator chung: checkout commit
ghi trong `export_manifest.json`, cài môi trường chung, import `restore_run`
từ `vigoemotions_classifications.paper_s1.sweep`, gọi
`restore_run(exported_run, new_temporary_directory, repo_root=checkout_path)`.
Hàm kiểm tra hash
file kết quả, tham chiếu và code training rồi khôi phục các file nguồn từ
checkout vào thư mục tạm. Không cần đường dẫn source/artifact Kaggle ban
đầu; vẫn dùng dataset hiện tại cùng manifest và pretrained backbone/cache.
Notebook đã dùng chính cơ chế này cho cell test tùy chọn.

`alpha_results.json/CSV` giữ mọi run; `selection.json` chọn điểm validation
Macro-F1 đầy đủ cao nhất, hòa chọn alpha nhỏ hơn, threshold luôn 0,5.
`EVALUATE_TEST=False` mặc định ở cell test, như E2; chỉ khi bật mới chạy test cho alpha đã chọn,
ghi `test_evaluation/` trong run tương ứng. Kết quả test không tham gia
selection. Chạy lại riêng cell train khôi phục và bỏ qua run hoàn tất,
không warm-start từ run alpha khác.

Sáu test notebook chạy với model nhỏ và dữ liệu tạm: thực thi bốn alpha
qua script điều phối mới và script train chung, kiểm tra đủ output, chọn bằng điểm chưa làm tròn
và tie-break, loại file trùng Git, lắp lại/evaluate sau khi xóa nguồn ban
đầu, phát hiện hash sai và bỏ qua run hoàn tất khi chạy lại cell. Tổng bộ
kiểm thử hiện tại là **88 test**. Chưa có kết quả validation GPU cho lưới
alpha; cần chạy notebook trên Kaggle để tạo các run thực nghiệm.

## 9. Cách diễn giải kết quả và mốc đối chiếu

Các mốc validation hiện có, đọc từ JSON artifacts ngày lập tài liệu:

| Run | Best epoch | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: |
| E1 `seed_42_20261211_110723` | 12 | 0,6164242876 | 0,6300084226 |
| E2 `seed_42_20261212_081511_573711` | 10 | 0,6175314196 | 0,6275363980 |

Cả hai run có checkpoint, validation predictions và manifest lưu trong
workspace; hai manifest trùng manifest dữ liệu local tại ngày đối chiếu.
Đây không phải kiểm toán lại toàn bộ checkpoint/predictions, và không phải
kết quả test. Ghi chú cũ nói chưa tải artifacts E2 không còn mô tả trạng thái
workspace ngày 14/12/2026. E3 chưa có kết quả.

So E3 với E2 để đánh giá đóng góp của biến đổi residual correlation trong
head này. Một seed hoặc mức tăng nhỏ chưa chứng minh cải thiện ổn định.
Tương quan âm không chứng minh đối lập ngữ nghĩa; thay đổi embedding tĩnh
không bảo đảm xác suất đầu ra tuân thủ quan hệ nhãn. Không diễn giải Pearson
là quan hệ nhân quả hay khả năng E3 luôn xử lý tốt hơn các nhãn hiếm.
