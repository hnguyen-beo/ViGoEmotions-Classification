# E3_paper_s1 — Nguồn tài liệu và quyết định thiết kế

Ngày đối chiếu: **14/12/2026**. Phiên bản: **1**.

Đi kèm [đặc tả E3](README.md). Tài liệu phân biệt nguồn nghiên cứu, proposal
của nhóm, protocol đang chạy và quyết định mới của đặc tả. Các mô tả dưới
đây là diễn giải, không phải trích nguyên văn. Chưa có kết quả thực nghiệm E3.

## 1. Danh mục nguồn

### S1 — Gaonkar et al., ACL 2020: cơ sở phương pháp

Radhika Gaonkar, Heeyoung Kwon, Mohaddeseh Bastan, Niranjan Balasubramanian,
Nathanael Chambers. *Modeling Label Semantics for Predicting Emotional Reactions*.
ACL 2020, trang 4687–4692.
[Trang xuất bản](https://aclanthology.org/2020.acl-main.426/),
[PDF](https://aclanthology.org/2020.acl-main.426.pdf).

Vị trí đọc: mục 3 ở trang PDF 2 và mục 4 ở trang PDF 3. Mục 4.1,
công thức (2)–(4), dùng ma trận quan hệ học được trên logits và loss bổ sung;
mục 4.2 thêm bán giám sát. Nguồn này hỗ trợ động lực nghiên cứu; không cung
cấp công thức E' của nhóm, quy tắc chuẩn hóa hàng hoặc lưới alpha E3 v1.

### S2 — Proposal của nhóm: nguồn trực tiếp công thức E3

[README tại commit 316ef16d76e72364bbba2758a41f09c486c85d86](https://github.com/hnguyen-beo/ViGoEmotions-Classification/blob/316ef16d76e72364bbba2758a41f09c486c85d86/README.md),
mục 4.2–4.3. Bản commit này cũng được đối chiếu qua lịch sử Git local.

Kế thừa từ mục 4.3: Pearson từ nhãn train, bỏ diagonal, xử lý phương sai 0,
chuẩn hóa hàng theo tổng trị tuyệt đối, giữ dấu, residual E' = E + α C̃ E
và đưa E' vào cosine head. Đây là proposal của dự án, không phải bằng chứng
thực nghiệm cho hiệu quả hoặc tuyên bố phương pháp mới.

Protocol trong mục 5.1 của proposal cũ có threshold tuning/early stopping.
E3 v1 dùng **protocol E1/E2 hiện tại ở S5**, gồm threshold 0,5 cố định và đủ
12 epoch; không áp dụng các mặc định cũ đó.

### S3 — ViGoEmotions và dữ liệu tác giả

*ViGoEmotions: A Benchmark Dataset For Fine-grained Emotion Detection on
Vietnamese Texts*, EACL 2026.
[Trang xuất bản](https://aclanthology.org/2026.eacl-long.129/),
[PDF](https://aclanthology.org/2026.eacl-long.129.pdf),
[dataset card](https://huggingface.co/datasets/uitnlp/vigoemotions).

Paper cung cấp benchmark/Scenario 1; Phụ lục C.2 cung cấp định nghĩa nhãn.
Nguồn mô tả đã biên tập cho E2 được truy tại
[label_description_sources.md](../e2_paper_s1/label_description_sources.md).
E3 dùng lại CSV và E đã chốt; không biên tập mô tả mới từ lỗi validation/test.

Nguồn tác giả được pin trong [sources.json E1](../paper_s1/sources.json):
reference commit `09b082d829920d08ab3c24535fbc730a5f377a14`. Manifest local
ghi HF dataset revision `30f14fcef576a641929a3ec0cbc8194caa4f8d3d` và
checksum CSV nguồn. Tên/ID theo mapping của pipeline; đủ 28 chiều gồm neutral.
Không lấy thứ tự nhãn từ một heatmap hay nhóm cảm xúc trong paper.

### S4 — ViSoBERT: cơ sở backbone

Nam Nguyen et al. *ViSoBERT: A Pre-Trained Language Model for Vietnamese
Social Media Text Processing*, EMNLP 2023.
[Trang xuất bản](https://aclanthology.org/2023.emnlp-main.315/).

Nguồn này hỗ trợ chọn backbone cho văn bản mạng xã hội tiếng Việt.
Revision, pooler, head và lịch train cụ thể của E3 kế thừa S5; không gán
cosine/residual head hoặc hyperparameter của nhóm cho paper ViSoBERT.

### S5 — Cấu hình, code và artifact E1/E2 hiện tại

Nguồn trực tiếp của protocol và giao diện triển khai:

- [Config E1](../../configs/e1_paper_s1.json), [config E2](../../configs/e2_paper_s1.json).
- [Đặc tả E1](../paper_s1/README.md), [đặc tả E2](../e2_paper_s1/README.md).
- [label_semantic.py](../../src/vigoemotions_classifications/paper_s1/label_semantic.py): cosine, projection, scale/bias, buffer E và khởi tạo encoder trước head.
- [label_embeddings.py](../../src/vigoemotions_classifications/paper_s1/label_embeddings.py): validation E, mapping, revision và checksum.
- [dataset.py](../../src/vigoemotions_classifications/paper_s1/dataset.py): slow tokenizer, model_text, labels float64 và seeded loader.
- [trainer.py](../../src/vigoemotions_classifications/paper_s1/trainer.py): weighted BCE, optimizer/scheduler, clipping, chọn checkpoint, fixed threshold và provenance.
- [embedding_verification.json](../e2_paper_s1/embedding_verification.json): ghi nhận kiểm tra E trước đó; không thay thế kiểm tra artifact ở mỗi lần dùng.
- [pyproject.toml](../../pyproject.toml) và [uv.lock](../../uv.lock): môi trường dùng chung.

Nếu mô tả lịch sử mâu thuẫn với code/config hiện tại, lấy fingerprint bên
dưới để xác định snapshot đã đọc, ghi thay đổi trước khi triển khai; không
âm thầm gộp hai protocol. Nguồn này xác định cách làm của dự án, không phải
bằng chứng rằng các lựa chọn đã tối ưu trên ViGoEmotions.

### S6 — NumPy 2.0: định nghĩa và trục tính Pearson

[numpy.corrcoef, tài liệu 2.0](https://numpy.org/doc/2.0/reference/generated/numpy.corrcoef.html).
NumPy 2.0.2 là phiên bản khai báo trong môi trường project.

Nguồn mô tả Pearson từ covariance và `rowvar=False` khi biến nằm ở các cột.
Đặc tả E3 dùng phép tính centered float64 tương đương và xử lý nhãn hằng
tường minh. Clip sai số số học, bỏ diagonal, chuẩn hóa signed row L1,
schema và tolerance validation là quy ước triển khai của nhóm; không gán
các quy ước đó cho NumPy.

## 2. Bảng phân định nguồn và quyết định

| Nội dung | Cơ sở | Quyết định E3 v1 |
| --- | --- | --- |
| Khai thác ngữ nghĩa/quan hệ nhãn | S1 | Động lực nghiên cứu; kiến trúc cụ thể theo S2/S5 |
| Residual E' và cosine head | S2, kế thừa head S5 | Một bước residual trước projection/L2 normalization |
| C từ multi-hot train | S2, định nghĩa Pearson S6 | Dùng toàn bộ train, không dùng predictions hoặc nhãn dev/test |
| Dấu, diagonal, chuẩn hóa hàng | S2 | Giữ dấu; bỏ self-correlation trước chuẩn hóa bằng tổng trị tuyệt đối |
| Nhãn hằng | S2 nêu xử lý phương sai 0 | Zero cả hàng/cột, ghi IDs; lỗi số học khác phải dừng |
| Dtype và tolerance | Quyết định nhóm theo môi trường S5 | C/chuẩn hóa tính float64; normalized buffer float32; tolerance ghi trong README |
| Alpha | S2 nêu chọn bằng validation | Cố định từng run; miền [0,1]; lưới [0, 0.1, 0.3, 0.5], seed 42, hòa chọn alpha nhỏ |
| E, W_h, W_e, scale, bias | S5 | Giữ nguyên E nguồn và cấu trúc tham số học được của E2 |
| Protocol và checkpoint | S5 | 12 epoch, weighted BCE, threshold 0,5, chọn validation Macro-F1 |
| Buffer/schema/provenance | Mở rộng cách lưu E2 ở S5 | Lưu riêng E, C̃, alpha; run có bản sao đầu vào và kiểm tra checksum |
| Neutral | Mapping S3/S5 | Giữ ID 27, không thêm ràng buộc đầu ra |

Không tài liệu nào ở trên bảo đảm residual Pearson sẽ tăng F1. V1 phải
kiểm chứng giả thuyết trên cùng protocol, ghi cả kết quả không cải thiện.
Không dùng kết quả paper S1 trên ROCStories làm mốc F1 trực tiếp cho ViGoEmotions.

## 3. Fingerprint nguồn local đã đối chiếu

Git HEAD lúc lập tài liệu: `e605a7a138bb8531e36f5c0a00ddcaa335087cca`.
Workspace đã có thay đổi ở hai notebook E1/E2 trước bước tài liệu này;
không khẳng định toàn bộ workspace trùng HEAD. SHA256 bên dưới lấy từ byte
file local ngày 14/12/2026, trước khi triển khai E3.

| File | SHA256 |
| --- | --- |
| `configs/e1_paper_s1.json` | `2822234b4d9c687f6711e229029e0e6d3aaebf53352e503111f05191774e19f8` |
| `configs/e2_paper_s1.json` | `ff64962ab3743ef7e6920b50c33cd41e2d1e0e8bb1cc709f2adf554ab0c03889` |
| `src/vigoemotions_classifications/paper_s1/label_semantic.py` | `d0293251c047a9c89cbeb6401614f8f590e12e7f1747ff004c4c43328797eb5c` |
| `src/vigoemotions_classifications/paper_s1/label_embeddings.py` | `828c043723e7450b45d6c270f0ac0e8447d7fed4cb6e1fe3b916d51a3216d02e` |
| `src/vigoemotions_classifications/paper_s1/trainer.py` | `f78835a22728d6cbdef5bd0bca7e92096c41517daf27128ad06310213bd69332` |
| `data/processed_paper_s1/train.jsonl` | `625ba0df4e5813403053466411104fcee16a4d201cde3790c479aba6909286d4` |
| `data/processed_paper_s1/label_mapping.json` | `37e5583576b4d9c601d3e1099b7eab3b343597e0a4f95b9913e14c5abe053793` |
| `data/processed_paper_s1/manifest.json` | `35ad0c3a89e43fb867593cfc18fe4d5f576876a4508906ca7625d610cb8d7215` |
| `data/label_descriptions.csv` | `464110ecc5880dd17ff9858e5b0148e2e3604a686832260ef2578bb6ae1e8757` |
| `docs/e2_paper_s1/label_description_sources.md` | `72bd0cc22acbc9d71b12116e11e10507790bba47ba092115ec5e5ffad954202d` |
| `artifacts/label_embeddings/E2_paper_s1/descriptions_v1.pt` | `5e33f917a1f131e8c1b7de24e3d18b32705c91cafa4ac77faedfe8e9c258fbb8` |
| `uv.lock` | `84fc9618ae45d450f5637bf628e9f842f885bd742ec00400a040dedebcb59f05` |

Hash tensor E được ghi ở verification E2:
`a90b7fdee6a99abf20c30d53a814a89c6925c10a47d1d0913f551ea0601e28de`.
Đó là hash byte tensor float32, khác hash file .pt chứa cả tensor/metadata.
Lượt đối chiếu này xác nhận hash file .pt; không chạy lại bộ kiểm thử tạo E.

Số liệu mốc trong README lấy từ `validation_metrics.json` ở các run local
`artifacts/experiments/E1_paper_s1/seed_42_20261211_110723/` và
`artifacts/experiments/E2_paper_s1/seed_42_20261212_081511_573711/`.
Hai `data_manifest.json` đã được so bằng nội dung JSON với manifest local
và khớp. Đây là kiểm tra nguồn/mốc tài liệu, không phải chạy lại đánh giá model.

## 4. Quy tắc thay đổi thiết kế và cách mô tả trong báo cáo

Thay công thức, cách chuẩn hóa/dấu, nguồn E, mô tả nhãn hoặc protocol phải
cập nhật phiên bản đặc tả trước khi chạy; thay nội dung ma trận hoặc thuật
toán phải đổi `correlation_version` và sinh artifact mới. Chỉ đổi alpha
trong lưới không tạo lại C. Thay tài liệu sources làm đổi source hash cần
sinh lại artifact có provenance tương ứng, không sửa metadata thủ công.

Khi báo cáo, mô tả: nhóm tham khảo hướng label semantics/correlation của S1,
triển khai residual Pearson tĩnh theo proposal S2 trên pipeline E1/E2 S5.
Không gọi là tái lập nguyên bản Gaonkar et al., không tuyên bố alpha tối ưu
toàn cục hoặc đóng góp lần đầu nếu chưa có khảo sát/chứng cứ tương ứng.
