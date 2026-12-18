# E2_paper_s1 — Thiết kế Label-Semantic Head

Ngày lập: 12/12/2026. Phiên bản thiết kế: 1.

Tài liệu này đặc tả E2 để triển khai tiếp trên baseline `E1_paper_s1`.
Các giá trị của lượt chạy đầu được xác định bên dưới. Bộ mô tả
[`descriptions_v1`](../../data/label_descriptions.csv) đã chốt ngày 12/12/2026;
đã có module tạo embedding, artifact E đã xác minh, semantic head và các bộ
kiểm thử. Bước 5 đã tích hợp cấu hình, trainer và evaluator E2. Lượt chạy Kaggle
seed 42 đã hoàn tất 12 epoch, chọn checkpoint epoch 10 bằng validation;
Macro-F1 0,617531 và Micro-F1 0,627536. Chưa đánh giá test. Xem
[so sánh E2 mới, E2 cũ và E1 mới](results_comparison_20261212.md).
Nguồn, nhật ký biên tập và kết quả
kiểm tra CSV nằm trong [nguồn mô tả nhãn](label_description_sources.md).

## 1. Mục tiêu và cơ sở nghiên cứu

Câu hỏi thực nghiệm: thay Linear Head của E1 bằng head sử dụng ngữ nghĩa mô tả
nhãn có cải thiện validation Macro-F1 và Micro-F1 trên cùng pipeline hay không?

| Nguồn | Vai trò trong thiết kế |
| --- | --- |
| [ViGoEmotions, EACL 2026](https://aclanthology.org/2026.eacl-long.129.pdf) | Benchmark và nguồn định nghĩa nhãn; chi tiết nguồn nằm ở tài liệu đi kèm. |
| [ViSoBERT, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.315/) | Cơ sở chọn backbone cho văn bản mạng xã hội tiếng Việt. |
| [Gaonkar et al., ACL 2020, mục 3](https://aclanthology.org/2020.acl-main.426.pdf) | Cơ sở khai thác ngữ nghĩa nhãn; paper dùng label attention và các câu nhãn làm đầu vào BERT. |
| [Proposal tại commit 316ef16](https://github.com/hnguyen-beo/ViGoEmotions-Classification/blob/316ef16d76e72364bbba2758a41f09c486c85d86/README.md), mục 4.2 | Nguồn trực tiếp của thiết kế mô tả tiếng Việt, E cố định và cosine head trong dự án. |

E2 là một thiết kế điều chỉnh của nhóm theo hướng label semantics. Không mô tả
cosine head này là kiến trúc tái lập nguyên bản Gaonkar et al. Các lựa chọn
pooling, dropout, chiều chiếu và scale dưới đây là quyết định triển khai của
nhóm để so sánh với E1; không gán chúng cho paper đó.

## 2. Kiến trúc và công thức

Với văn bản x, lấy vector từ `pooler_output` của ViSoBERT rồi áp dụng dropout:

$$
u(x)=\operatorname{pooler\_output}(\operatorname{ViSoBERT}_{\theta}(x)),
\qquad h=\operatorname{Dropout}_{0.2}(u(x)).
$$

Trong chế độ đánh giá, dropout là phép đồng nhất. Mô tả tiếng Việt của nhãn i
được mã hóa trước bởi một bản ViSoBERT khởi tạo từ cùng nguồn pretrained:

$$
e_i=\operatorname{stopgrad}\left(
\operatorname{pooler\_output}(\operatorname{ViSoBERT}_{\theta_0}(t_i))
\right),\qquad E\in\mathbb{R}^{28\times d}.
$$

Encoder tạo E ở chế độ `eval`, không gradient, không dùng checkpoint E1 đã
fine-tune. Sau bước tạo E, encoder này không tham gia vòng lặp huấn luyện.
Encoder văn bản của E2 được fine-tune độc lập từ pretrained, không tiếp tục
huấn luyện từ E1 và không chia sẻ tham số sống với encoder tạo E.

Giữ công thức đã chốt trong proposal:

$$
\boxed{z_i=s\cdot\cos(W_hh,\;W_ee_i)+b_i,\qquad s>0}
$$

$$
p_i=\sigma(z_i),\qquad \widehat{y}_i=\mathbb{1}[p_i\geq0.5].
$$

| Ký hiệu | Kích thước / ý nghĩa | Huấn luyện |
| --- | --- | --- |
| d | `encoder.config.hidden_size` | Lấy từ cấu hình backbone |
| k | Chiều không gian chiếu, lượt đầu k = d | Cố định trong cấu hình |
| h | Vector văn bản, d chiều | Gradient qua encoder văn bản |
| E | 28 hàng theo label ID, mỗi hàng d chiều | Buffer cố định, nằm trong checkpoint |
| W_h, W_e | Mỗi ma trận k × d; phép chiếu không có bias | Được học |
| s | Scale chung cho 28 nhãn; đặt s = exp(a) | Học a, khởi tạo a = log(10) |
| b | 28 bias, khởi tạo bằng 0 | Được học |
| Z | Logits, batch size × 28 | Đưa trực tiếp vào loss |

Hai ma trận chiếu dùng khởi tạo mặc định của lớp linear PyTorch sau khi đặt
seed. Chiều chiếu k = d và scale ban đầu 10 kế thừa lựa chọn trong code E2 cũ
tại commit `316ef16`, không phải siêu tham số đã được chứng minh tối ưu.
Cosine được tính bằng chuẩn hóa L2 có epsilon 1e-12 trên chiều đặc trưng, rồi
nhân ma trận văn bản với chuyển vị ma trận nhãn. Kiểm tra logits/loss hữu hạn;
không áp dụng sigmoid trong model trước `BCEWithLogitsLoss`.

E cố định không đồng nghĩa W_e cố định: các vector sau phép chiếu W_e vẫn được
học. E2 chưa sử dụng Pearson hoặc thay đổi E bằng tương quan; phần đó thuộc E3.

### Triển khai semantic head và model

[`paper_s1/label_semantic.py`](../../src/vigoemotions_classifications/paper_s1/label_semantic.py)
gồm `LabelSemanticHead` và `LabelSemanticModel`. Model dùng cùng giao diện
`forward(input_ids, attention_mask)` với E1 và trả logits batch size × 28.

`LabelSemanticModel(config, mapping=..., embeddings_path=..., ...)` nạp artifact
qua loader ở bước 3 trước khi nối với encoder văn bản. Constructor kiểm tra
mapping, revision, kích thước và các tùy chọn head; có thể truyền thêm
`descriptions_path` để đối chiếu CSV. Mặc định `projection_dim=None` được đổi
thành d, `initial_scale=10.0`; các trường còn lại lấy từ protocol chung.
Đặt seed trước khi tạo model. Encoder được tạo trước head để giữ đúng trạng
thái ngẫu nhiên khi khởi tạo pooler; toàn bộ encoder văn bản được fine-tune.

E được clone vào persistent buffer `head.label_embeddings`, có trong
`state_dict`, không nằm trong `named_parameters()` hoặc optimizer. Hai phép
chiếu, `head.log_scale` và `head.bias` là tham số học được. Head không cache
vector W_e E đã detach, nên gradient vẫn đi qua W_e ở mỗi forward. Model không
mã hóa lại mô tả trong vòng lặp train hoặc khi nạp state_dict.

Scale dùng đúng `exp(log_scale)`, không clamp thay đổi công thức. Giá trị khởi
tạo hoặc scale tính được gây overflow/underflow sẽ bị từ chối thay vì tiếp tục
với scale không hữu hạn hoặc bằng 0. Model hiện cần artifact nguồn để khởi tạo
và kiểm tra danh tính nhãn; state_dict sau đó khôi phục E đã lưu trong checkpoint.
Trainer lưu bản sao artifact vào run, nên evaluator không cần đường dẫn artifact
gốc hoặc mã hóa lại mô tả khi chuyển run sang máy khác.

## 3. Protocol chung với E1

Các lượt train mới từ 18/12/2026 bật deterministic algorithms trong trainer
chung. Xem [hướng dẫn kiểm tra và chạy E2/E3 α = 0](../e3_paper_s1/deterministic_training_guide.md).

Nguồn đối chiếu hiện tại: [cấu hình E1](../../configs/e1_paper_s1.json),
[model E1](../../src/vigoemotions_classifications/paper_s1/model.py),
[dataset](../../src/vigoemotions_classifications/paper_s1/dataset.py),
[trainer](../../src/vigoemotions_classifications/paper_s1/trainer.py) và
[tài liệu E1](../paper_s1/README.md). Bảng này chốt lượt đầu của E2 theo source
E1 đang có, không lấy các mặc định train từ proposal cũ.

| Thành phần | Lượt đầu E2 |
| --- | --- |
| Backbone | `uitnlp/visobert` |
| Model/tokenizer revision | `196a62afad9cbe4f52a54aabad828b13f0eec59a` |
| Reference revision dữ liệu | `09b082d829920d08ab3c24535fbc730a5f377a14` |
| Dữ liệu | Cùng `data/processed_paper_s1/` và manifest với E1 |
| Train / validation / test | 16.531 / 2.066 / 2.067; giữ split, ID và toàn bộ mẫu |
| Tiền xử lý văn bản | Scenario 1 + PyVi; đọc `model_text` đã chuẩn bị |
| Tokenizer | Slow tokenizer, `use_fast=False` |
| Max length / padding | 200 / `max_length` |
| Số nhãn | 28, đúng mapping dữ liệu |
| Text pooling / head dropout | `pooler_output` / 0,2 |
| Hidden / attention dropout | 0,1 / 0,1 |
| Seed huấn luyện lượt đầu | 42 |
| Batch size / epoch | 32 / đủ 12, không early stopping |
| Loss | `BCEWithLogitsLoss`, pos_weight_i = (N − n_i) / n_i, chỉ từ train |
| Dtype | Model và E float32; labels và pos_weight float64 như E1 |
| Optimizer | AdamW, LR 5e-5, weight decay 0,01, cùng cách nhóm tham số như E1 |
| Scheduler | Linear, warmup một epoch rồi decay về 0 |
| Gradient clipping | Norm 1,0 |
| Checkpoint | Validation Macro-F1 cao nhất; giữ checkpoint trước nếu hòa |
| Threshold | Cố định 0,5 cho validation và test, không tìm ngưỡng |
| Môi trường | Python 3.11 mặc định; dùng `pyproject.toml` và `uv.lock` chung |

Không tự loại trùng, đổi ground truth hoặc thêm quy tắc ép `neutral` loại trừ
nhãn khác trong lượt này. Nếu làm thêm xử lý dữ liệu hay threshold tuning,
phải đặt thành protocol riêng và áp dụng đồng nhất cho các mô hình so sánh.

Train chỉ đọc train/validation. Chỉ chạy dự đoán và tính metrics test sau khi
chốt cấu hình bằng validation; việc kiểm tra hash manifest không dùng kết quả
test để lựa chọn mô hình. Không chọn epoch, mô tả, pooling hoặc scale theo test.

E1 mới trong [notebook 03a](../../notebooks/03a_training_baseline_paper_s1.ipynb)
và artifacts hiện tại, run `seed_42_20261211_110723`, có validation Macro-F1
0,616424 và Micro-F1 0,630008, best epoch 12. Mốc 0,615776 / 0,630094 trong
[báo cáo trước](../paper_s1/baseline_comparison_20261211.md) thuộc lượt notebook
trước đó. [So sánh ngày 12/12](results_comparison_20261212.md) dùng run E1 hiện
có và ghi rõ phạm vi xác minh E2; cần lưu đủ artifacts Kaggle.

## 4. Tạo và quản lý embedding nhãn

Đầu vào là [CSV mô tả v1](../../data/label_descriptions.csv) đã chốt và mapping
của dữ liệu Scenario 1.
CSV chỉ chứa ID, tên nhãn và mô tả tiếng Việt; nguồn và các quyết định biên tập
được quản lý trong [tài liệu nguồn](label_description_sources.md).

Quy trình đã chọn cho lượt đầu:

1. Kiểm tra đủ 28 ID liên tiếp, tên khớp mapping, mô tả không rỗng và không trùng.
2. Chuẩn hóa mô tả bằng cùng `Scenario1Normalizer`, sau đó PyVi đúng một lần.
   Kiểm tra lại chuỗi sau biến đổi để phát hiện mô tả bị nhập làm một.
3. Dùng cùng slow tokenizer, revision, max length 200 và fixed padding như E1.
   Chỉ đưa nội dung `description_vi` vào encoder; không ghép ID, tên nhãn tiếng
   Anh, nguồn trích dẫn, ví dụ, prompt hay danh sách nhãn tương quan.
4. Đặt seed tạo embedding là 42 trước khi khởi tạo encoder; lấy `pooler_output`
   trong `eval` và không gradient, lưu E float32 trên CPU.
5. Nếu có mô tả vượt giới hạn, sửa ngắn theo nguồn và tạo lại phiên bản mô tả;
   không âm thầm chấp nhận cắt mất nội dung. Ghi độ dài token thực tế.
6. Lưu artifact E cùng provenance. Dùng lại đúng artifact này giữa các seed
   huấn luyện; đặt lại seed huấn luyện trước khi khởi tạo model văn bản và head.

Artifact đầu ra: `artifacts/label_embeddings/E2_paper_s1/descriptions_v1.pt`.
Module nằm ở
[`paper_s1/label_embeddings.py`](../../src/vigoemotions_classifications/paper_s1/label_embeddings.py),
điểm chạy là
[`scripts/build_label_embeddings_paper_s1.py`](../../scripts/build_label_embeddings_paper_s1.py).
Chạy từ thư mục gốc; chỉ đọc CSV, mapping và tài nguyên encoder, không đọc
nội dung mẫu train/validation/test:

```bash
uv run --locked python scripts/build_label_embeddings_paper_s1.py \
  --device cpu --batch-size 4 --num-threads 4 --local-files-only
```

Cờ `--local-files-only` yêu cầu model/tokenizer đã có trong cache. Bỏ cờ này
nếu cần tải tài nguyên tại revision đã pin. Script mặc định đọc cấu hình E1
để dùng đúng protocol backbone đã chốt, chưa cần tạo cấu hình E2 ở bước này.
Có thể truyền đường dẫn mapping/CSV/source/output khác bằng các tùy chọn
`--mapping-path`, `--descriptions-path`, `--sources-path`, `--output-path`.
Script từ chối ghi đè artifact đã có; dùng đúng artifact v1 cho các seed train.

Artifact lưu được đọc bằng `torch.load(..., map_location='cpu', weights_only=True)`.
Hàm `load_label_embeddings(path, mapping=..., config=..., descriptions_path=...)`
kiểm tra mapping/tên theo hàng, protocol, tensor và hash; CSV truyền vào cũng
được so với nguồn đã lưu. Đây là kiểm tra tính nhất quán, không phải chứng minh
chất lượng ngữ nghĩa của E. Mã kiểm thử ở
[`tests/test_label_embeddings_paper_s1.py`](../../tests/test_label_embeddings_paper_s1.py):

```bash
PYTHONPATH=src uv run --locked python -m unittest discover \
  -s tests -p test_label_embeddings_paper_s1.py -v
```

Kết quả xác minh thực tế ngày 12/12/2026 được lưu trong
[`embedding_verification.json`](embedding_verification.json):

- E có kích thước 28 × 768, float32 trên CPU, không gradient; không có vector
  0, giá trị không hữu hạn hoặc hàng trùng nhau.
- Mapping, mô tả và chuỗi sau chuẩn hóa/PyVi khớp CSV v1; hash nguồn/code khớp.
- Nạp lại bằng `weights_only=True` thành công; hoán đổi ID nhãn hoặc sửa tensor
  bị từ chối. Tạo lại bằng một encoder mới với cùng seed/cấu hình cho E giống
  hệt từng phần tử (`rtol=0`, `atol=0`).
- 9 kiểm thử embedding và 7 kiểm thử E1 hiện có đều đạt; không đọc nội dung
  mẫu dataset để tạo E và không huấn luyện classifier.

Checkpoint pretrained thực tế thiếu `pooler.dense.weight` và
`pooler.dense.bias`: hai tham số này được khởi tạo mới với seed 42, còn encoder
được tải từ revision đã pin. Vì vậy E sử dụng một pooler chưa fine-tune, không
phải pooler đã được pretrained sẵn. Đặc tính này được ghi trong `loading_info`
của artifact và báo cáo xác minh; giữ cách pooling đã chốt để so với E1.
Nếu khảo sát pooling khác, ghi thành thí nghiệm riêng.

File `.pt` được bỏ qua bởi quy tắc `/artifacts/` trong `.gitignore` gốc; lưu artifact
này cùng các đầu vào đã chốt để dùng lại trên Kaggle. Không chỉ dựa vào commit
Git để giả định file embedding đã được chuyển sang máy khác.

Metadata tối thiểu: phiên bản artifact/mô tả; E và hash nội dung tensor; mapping
và tên nhãn theo hàng; mô tả gốc và chuỗi thực mã hóa; SHA256 CSV/mapping/tài liệu
nguồn; revision encoder/tokenizer; tokenizer class; pooling; seed; max length;
padding; quy trình chuẩn hóa; độ dài token; d và dtype; phiên bản thư viện;
commit/hash code tạo E. Lưu các thông báo tham số thiếu hoặc được khởi tạo mới
khi tải pretrained nếu có, để seed không bị bỏ sót trong provenance.

Khi huấn luyện, kiểm tra mapping, kích thước, dtype, giá trị hữu hạn và vector
khác 0. Đăng ký E là buffer cố định, có trong `state_dict`; optimizer không cập
nhật E. Lưu hash artifact nguồn trong run. Nạp checkpoint để đánh giá phải dùng
E đã lưu trong checkpoint, không mã hóa lại mô tả với encoder đã fine-tune.

## 5. Tổ chức file và tích hợp

CSV đã được kiểm tra ở bước 2; module/script tạo E và các kiểm thử artifact
đã có ở bước 3. Bước 4 đã có semantic head, model và kiểm tra gradient/checkpoint.
Bước 5 đã có cấu hình train và trainer/evaluator E2. Notebook Kaggle gọi lại
các script này, dùng cùng môi trường khóa và chỉ xuất artifacts của thí nghiệm.

| File | Trách nhiệm |
| --- | --- |
| `data/label_descriptions.csv` | Đã chốt `descriptions_v1`, đủ 28 nhãn và đúng mapping |
| `configs/e2_paper_s1.json` | Đã có: protocol chung và cấu hình semantic head |
| `paper_s1/label_embeddings.py` trong package | Đã có: kiểm tra CSV, mã hóa và quản lý artifact E |
| `paper_s1/label_semantic.py` trong package | Đã có: semantic head và model E2, trả logits |
| `scripts/build_label_embeddings_paper_s1.py` | Đã có: tạo E và xác minh artifact sau lưu |
| `scripts/train_e2_paper_s1.py` | Đã có: kiểm tra đầu vào và điều phối train |
| `scripts/evaluate_e2_paper_s1.py` | Đã có: khôi phục E2 từ run và đánh giá test |
| `notebooks/03b_training_semantic_paper_s1.ipynb` | Đã có: điều phối Kaggle, gọi script, chỉ xuất artifacts |
| `tests/test_e2_training_paper_s1.py` | Đã có: tích hợp train, provenance, chuyển run và khôi phục E2 khi evaluate |
| `tests/test_label_semantic_paper_s1.py` | Đã có: công thức, buffer E, gradient, checkpoint và lỗi đầu vào |
| `tests/test_label_embeddings_paper_s1.py` | Đã có: mapping, hash, lưu/nạp, frozen inference và các trường hợp sai |
| `scripts/check_label_semantic_paper_s1.py` | Đã có: smoke test một batch train bằng ViSoBERT thật |

Giữ `paper_s1/model.py` làm E1, không cần tạo thêm `baseline.py`. Dùng lại
dataset, tiền xử lý, metrics và logic train; E3 sau này có thể dùng lại head E2.

`build_model()` chọn model theo `model_type`: `label_semantic` cho E2,
`linear` cho E1; cấu hình E1 cũ thiếu trường này vẫn dùng linear head.
`fit()` lưu loại model, chiều chiếu thực tế, scale khởi tạo, phiên bản mô tả,
provenance E và số tham số. Vòng lặp train dùng chung AdamW, pos_weight chỉ từ
train, scheduler, clipping và chọn checkpoint bằng validation như E1.

`evaluate_saved()` chọn đúng model từ cấu hình run, nạp state_dict bằng
`weights_only=True`, kiểm tra hash E trong checkpoint so với provenance, rồi
chỉ dự đoán test ở threshold 0,5. Đầu vào train/evaluate bị từ chối nếu mapping,
revision, phiên bản mô tả, CSV, tài liệu nguồn hoặc artifact E lệch. Trainer
kiểm tra E không đổi khi khôi phục checkpoint tốt nhất.

Kết quả dự kiến nằm trong
`artifacts/experiments/E2_paper_s1/seed_<seed>_<timestamp>/` (timestamp UTC). Mỗi run lưu đủ
checkpoint có E, config, mapping, manifest, pos_weight, threshold, history,
validation metrics/predictions/per-label metrics, runtime, môi trường,
commit/status/hash code và provenance E. Test có thư mục đầu ra riêng như E1.
`record_environment()` ghi thêm Python/platform/CUDA, hash cấu hình E1/E2 và
bản sao `pyproject.toml`, `uv.lock`, `.python-version`.

### Chạy trên Kaggle

Mở [notebook E2](../../notebooks/03b_training_semantic_paper_s1.ipynb), bật
Internet và GPU. Đưa các file E2 mới lên nhánh GitHub được chọn ở `REPO_REF`
trước khi chạy. Notebook clone source một lần và dùng lại khi chạy lại cell;
nếu cần lấy code mới hoặc đổi nhánh/tag, khởi động phiên Kaggle mới.

Dùng **Add Input** để gắn Dataset E1 chứa trực tiếp 5 file dữ liệu đã chuẩn bị:
`train.jsonl`, `validation.jsonl`, `test.jsonl`, `label_mapping.json`,
`manifest.json`. Gắn thêm Dataset chứa
`artifacts/label_embeddings/E2_paper_s1/descriptions_v1.pt` đã tạo ở bước 3
trên máy cá nhân. File `.pt` này không có trong GitHub vì bị Git bỏ qua; upload
một lần vào Kaggle Dataset rồi dùng lại giữa các seed. Có thể đặt file E trong
cùng Dataset dữ liệu hoặc một Dataset riêng, miễn `EMBEDDINGS_PATH` trỏ đúng.

Sửa `DATA_DIR` và `EMBEDDINGS_PATH` ở mục 1 của notebook theo đường dẫn Input
thực tế. Có thể đổi `SEED`, `NUM_WORKERS` và nhánh/tag `REPO_REF`. Mục 3 kiểm
tra SHA256 artifact v1 theo báo cáo xác minh và GPU. Trainer ở mục 4 kiểm tra
manifest, mapping, mô tả và nguồn bằng pipeline chung, trước vòng lặp huấn luyện.
Notebook không tạo lại embedding hoặc dữ liệu.

Source, môi trường Python 3.11, thư viện và cache nằm trong
`/tmp/E2_paper_s1_workspace/`; cài bằng `uv sync --locked` từ `uv.lock` chung.
Dữ liệu và E được đọc trực tiếp từ `/kaggle/input/`. Notebook chỉ chủ động ghi
artifacts vào `/kaggle/working/artifacts/experiments/E2_paper_s1/`; không sao
chép repo, môi trường hoặc các split dữ liệu vào Output và không tạo ZIP lặp
lại checkpoint. Các bản chụp nhỏ của đầu vào mô tả/cấu hình trong run là
metadata cần để khôi phục, giữ cùng checkpoint và provenance.

Chạy lần lượt các cell để train đủ 12 epoch và xem kết quả validation.
`EVALUATE_TEST=False` mặc định; chỉ đổi thành `True` sau khi chốt cấu hình
bằng validation. Khi lưu phiên bản đã chạy trên Kaggle, tải toàn bộ thư mục
`artifacts` trong Output về máy; không cần tải repo hoặc môi trường trong `/tmp`.
Notebook mới chưa có output, execution count hoặc metadata từ run cũ.

### Chạy bằng script

Chạy từ thư mục gốc, dùng lại artifact `descriptions_v1` đã tạo ở bước 3:

```bash
uv sync --locked
uv run --locked python scripts/train_e2_paper_s1.py --smoke-test --local-files-only
uv run --locked python scripts/train_e2_paper_s1.py --seed 42
```

Train mặc định đủ 12 epoch, chỉ tạo loader train/validation; kiểm tra manifest
bao gồm hash các file đã chuẩn bị. Smoke test chỉ dùng một batch train và không
ghi run. `--local-files-only` yêu cầu model/tokenizer đã có trong cache.

Có thể truyền `--data-dir`, `--embeddings-path`, `--descriptions-path`,
`--sources-path`, `--num-workers`, `--device`, `--output-dir` hoặc `--config`.
Đường dẫn tương đối trong cấu hình E2 được tính từ gốc repo; đường dẫn truyền
qua các cờ CLI được tính từ thư mục chạy lệnh. Script từ chối ghi đè run đã có.
Cấu hình mặc định giữ toàn bộ trường protocol E1, thêm `projection_dim=null`
(tức k=d), `initial_scale=10.0` và nguồn mô tả/embedding.

Sau khi chốt cấu hình bằng validation, thay đường dẫn dưới đây bằng run đã chọn:

```bash
uv run --locked python scripts/evaluate_e2_paper_s1.py \
  --run-dir 'artifacts/experiments/E2_paper_s1/seed_42_<timestamp>' \
  --data-dir data/processed_paper_s1
```

Evaluator dùng `label_embeddings.pt`, `label_descriptions.csv` và
`label_description_sources.md` đã sao chép vào run; `embedding_provenance.json`
lưu hash artifact, metadata nguồn, đường dẫn gốc và thông báo tải encoder.
`config.json` chứa cấu hình thực dùng với đường dẫn nội bộ tương đối;
`source_config.json` giữ JSON đầu vào nếu chạy bằng CLI. Khi chuyển máy, mang
toàn bộ run và dữ liệu đã chuẩn bị khớp manifest; backbone/tokenizer vẫn cần
có trong cache hoặc tải tại revision đã pin.

### Kết quả bước 5

35 kiểm thử đạt: 9 kiểm thử tích hợp mới cùng 26 kiểm thử bước trước. Kiểm thử
tích hợp chạy train 2 epoch trên dữ liệu giả và encoder nhỏ, kiểm tra E cố định,
lưu đúng metadata, giữ checkpoint trước khi validation hòa, từ chối đổi
threshold/warmup, và từ chối nguồn hoặc E trong checkpoint bị sửa. Sau khi
chuyển run và xóa artifact/CSV/source gốc, evaluator vẫn khôi phục đúng E2 và
cho probabilities trùng từng phần tử; không tạo optimizer/scheduler để train lại.

```bash
PYTHONPATH=src uv run --locked python -m unittest discover \
  -s tests -p '*paper_s1.py' -v
```

Smoke test qua CLI E2 với ViSoBERT thật, artifact v1 và một batch train 2 mẫu
trên CPU cũng đạt (`loss=1.207624`), không tạo run và không đánh giá test.
Đây là xác minh tích hợp, chưa phải thực nghiệm E2 đủ 12 epoch.

Lượt Kaggle đủ 12 epoch đã hoàn tất ngày 12/12/2026, run
`seed_42_20261212_081511_573711`: validation Macro-F1 **61,75%**, Micro-F1
**62,75%**, best epoch **10**. E2 hơn E1 hiện tại khoảng **0,11 điểm Macro-F1**,
nhưng Micro-F1, precision và subset accuracy thấp hơn. Đây là một seed,
chưa chứng minh E2 vượt E1 ổn định. Kết quả, nguồn và giới hạn đối chiếu nằm
trong [báo cáo so sánh](results_comparison_20261212.md).

## 6. Tiêu chí kiểm tra khi triển khai

- Mapping của CSV, E, dataset và đầu ra model trùng nhau; dữ liệu lệch bị từ chối.
- Một batch cho logits hữu hạn đúng kích thước; loss dùng logits trực tiếp.
- Sau backward/optimizer step, E không thay đổi; encoder văn bản, hai phép chiếu,
  scale và bias nhận gradient; không đòi bước đầu có LR warmup bằng 0 phải đổi trọng số.
- Lưu/nạp checkpoint cho cùng dự đoán trong `eval` với cùng đầu vào.
- Đánh giá test nạp đúng E2, không train hoặc chọn threshold lại.
- Run dùng đúng manifest và protocol E1; ghi được source/hash của mô tả và E.

### Kết quả bước 4

Đã chạy 10 kiểm thử semantic head/model cùng 9 kiểm thử embedding và 7 kiểm thử
E1, tổng cộng 26 kiểm thử đạt. Bộ kiểm thử đối chiếu công thức bằng phép tính
tay, kiểm tra pooling/dropout, E không nhận gradient và không alias tensor
nguồn, gradient/cập nhật tham số, lỗi cấu hình và lưu/nạp một model mới.

```bash
PYTHONPATH=src uv run --locked python -m unittest discover \
  -s tests -p test_label_semantic_paper_s1.py -v
```

Kiểm tra riêng với ViSoBERT thật được thực hiện bằng
[`check_label_semantic_paper_s1.py`](../../scripts/check_label_semantic_paper_s1.py).
Script kiểm tra hash train với manifest, chỉ lấy một batch train, tính loss
với pos_weight từ toàn bộ train, backward và thực hiện một bước AdamW với LR
dương 5e-5. Bước cập nhật này kiểm tra kết nối gradient, không mô phỏng scheduler
warmup và không tạo một run huấn luyện đầy đủ.

```bash
uv run --locked python scripts/check_label_semantic_paper_s1.py \
  --device cpu --batch-size 2 --num-threads 4 --local-files-only
```

Script từ chối ghi đè báo cáo cũ; khi chạy lại, truyền `--output-path` mới.
Kết quả của lần kiểm tra hiện tại nằm trong
[`semantic_head_verification.json`](semantic_head_verification.json):

- Logits 2 × 28, loss hữu hạn; cả 199 tensor tham số backbone và tất cả nhóm
  tham số head nhận gradient hữu hạn, khác 0.
- Các trọng số được theo dõi của encoder, pooler, hai phép chiếu, scale và bias
  có thay đổi sau optimizer step. E không nằm trong optimizer, không có gradient
  và giữ nguyên từng phần tử; file artifact gốc cũng không thay đổi.
- Checkpoint tạm chứa E; sau khi cố ý thay E và bias trong model, nạp lại
  state_dict khôi phục chính xác cả E và logits ở chế độ eval.

Checkpoint smoke được xóa sau kiểm tra; không lưu nó làm checkpoint E2 để đánh
giá thực nghiệm. Báo cáo smoke không phải nguồn metrics validation/test;
kết quả validation của lượt Kaggle nằm trong báo cáo so sánh nêu trên.

So sánh chính gồm Macro-F1, Micro-F1, weighted F1, precision/recall, F1 từng nhãn,
subset accuracy và Hamming loss; ghi thời gian và số tham số. Ưu tiên thêm nhiều
seed với cùng danh sách seed cho E1/E2 khi tài nguyên cho phép.

E1–E2 đánh giá cả thay đổi head lẫn thông tin nhãn. Một đối chứng tùy tài nguyên
là E2 với embedding ngẫu nhiên cố định, cùng kích thước/head/protocol và có seed
riêng được ghi lại. Cả phép chiếu nhãn được học và cấu trúc head có thể ảnh hưởng
kết quả; một run E2 tốt hơn E1 chưa đủ quy mọi cải thiện cho ngữ nghĩa mô tả.

## 7. Bước kế tiếp

CSV đã đủ 28 nhãn, không trùng sau chuẩn hóa/PyVi và có độ dài 27–40 token
gồm token đặc biệt với tokenizer đã pin; chi tiết và SHA256 ở tài liệu nguồn.
Bước 5 đã hoàn tất cấu hình E2 và tích hợp trainer/evaluator theo mục 5.
Notebook điều phối Kaggle đã chạy đủ 12 epoch và có metrics validation.
Tiếp theo là lưu trọn artifacts E2, đối chiếu manifest/provenance với E1 và
đánh giá thêm nhiều seed. Chỉ đánh giá test sau khi chốt cấu hình bằng
validation; hiện cell test vẫn tắt và artifacts E2 chưa có trong workspace local.
Các lựa chọn thay pooling hoặc tìm siêu tham số ngoài lượt đầu phải được ghi
thành thực nghiệm bổ sung trước khi đánh giá test.
