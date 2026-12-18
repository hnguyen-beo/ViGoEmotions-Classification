**Hướng dẫn thực nghiệm đóng băng E2 và học riêng correction**

Notebook để chạy: [03d_frozen_correction_probe.ipynb](../../notebooks/03d_frozen_correction_probe.ipynb).
Runner tương ứng: [run_frozen_correction_probe.py](../../scripts/run_frozen_correction_probe.py).
Notebook đính kèm toàn bộ runner và lấy source nền đúng commit của baseline,
nên có thể upload notebook lên Kaggle và chạy ngay với các input đã có; không
cần push script mới lên GitHub trước.

Mục tiêu là kiểm tra nhánh correction có thêm thông tin hữu ích khi đầu ra
E2 được giữ cố định. Đây là một protocol mới, tách khỏi E3 v2 train toàn bộ
mô hình từ pretrained. Hướng dẫn này chưa phải kết quả thực nghiệm GPU.

**Thiết kế cố định trước khi bắt đầu.**

| Thành phần | Thiết lập |
| --- | --- |
| Mô hình nền | `baseline_seed_42`, E2 tương đương E3 alpha=0, best epoch 10 |
| Checkpoint SHA256 | `a00acb37ebed7a75bb2c4e7d82708ee5ca134b747c28a6351dad63bffcff4076` |
| Validation Macro-F1 gốc | `0.6188777759382444` |
| Phần đóng băng | Toàn bộ ViSoBERT và semantic head E2 |
| Phần được học | Edge weights, gate weight và gate bias; 22.316 tham số |
| Dữ liệu cache | 16.531 mẫu train và 2.066 mẫu validation |
| Features | Pooler output đi qua head dropout ở eval mode; shape N × 768 |
| Logits nền | Đầu ra semantic head baseline; shape N × 28 |
| Graph | `positive`, `shuffled_positive`; cùng artifact Pearson train-only |
| Graph seed | 42, không đổi giữa các LR/branch seed |
| Alpha / gate init / edge init | 1 / 0,1 / 0 |
| LR nhánh | `1e-4`, `1e-3`, `3e-3` |
| Branch seed lần đầu | `(42,)`; chỉ điều khiển thứ tự minibatch |
| Batch / epoch | 32 / 12 |
| Loss | Weighted BCE, pos_weight=(N−n_i)/n_i tính từ train |
| Optimizer | AdamW, weight decay 0,01, gradient clipping 1 |
| Scheduler | Warmup một epoch, sau đó linear decay |
| Chọn checkpoint | Validation Macro-F1 cao nhất trong 12 epoch; hòa giữ epoch sớm hơn |
| Threshold | 0,5 cố định |

Giữ cùng một checkpoint nền cho toàn bộ thí nghiệm. Một seed đầu tiên tạo
**6 lượt train nhánh**: hai graph × ba LR. Baseline không được train lại.
Nếu dùng ba branch seed 42/43/44 sẽ có 18 lượt train nhánh, nhưng vẫn chỉ có
một encoder baseline seed 42; đây không phải ba seed mô hình nền độc lập.

**Bước 1: tạo notebook Kaggle và gắn input.**

Tải notebook 03d ở liên kết trên về máy rồi import/upload nó vào Kaggle. Có thể
tạo notebook mới thay vì sửa notebook gated đã chạy để giữ kết quả v2 riêng.
Gắn hai dataset bạn đã dùng:

1. `hgnyune/vigoemotions`: cần `train.jsonl`, `validation.jsonl`, mapping cùng
   bộ preprocessing hiện tại.
2. `danvi12/e3-baseline-seed-42`: cần nguyên thư mục `baseline_seed_42` đã export,
   gồm `export_manifest.json`, `best_model.pt`, `label_embeddings.pt`,
   `label_correlation.pt`, config, predictions, metrics và provenance.

Chọn GPU T4 và bật Internet. GPU dùng để cache features/logits một lượt;
training nhánh từ cache chạy trên CPU. Có thể đặt `CACHE_DEVICE="cpu"` nếu
không có GPU, nhưng bước cache sẽ chậm hơn.

**Bước 2: kiểm tra cell cấu hình.**

Mặc định notebook đã đặt:

```python
DATA_DIR = Path("/kaggle/input/datasets/hgnyune/vigoemotions")
BASELINE_SOURCE = Path(
    "/kaggle/input/datasets/danvi12/e3-baseline-seed-42/baseline_seed_42"
)
LRS = (1e-4, 1e-3, 3e-3)
SEEDS = (42,)
EPOCHS = 12
CACHE_DEVICE = "cuda"
NUM_WORKERS = 2
```

Có fallback cho kiểu mount Kaggle cũ không có tiền tố `datasets/<owner>/`.
Nếu assert đường dẫn báo lỗi, dùng đúng đường dẫn hiện trong panel Input;
`BASELINE_SOURCE` phải trỏ vào thư mục **chứa trực tiếp** `export_manifest.json`.
Không trỏ vào `gated_seed_42` hoặc `gated_shuffled_seed_42`: các checkpoint
đó đã thay đổi cả mô hình nền trong khi train end-to-end.

Giữ các LR/seed/epoch như trên cho vòng đầu. Notebook đọc commit từ export
manifest baseline để lấy đúng source, cài Python 3.11 cùng `uv.lock`, sau đó
ghi runner đính kèm vào workspace `/tmp`.

**Bước 3: chạy các cell cài môi trường và cache.**

Chạy lần lượt các cell. Phần cache thực hiện các thao tác sau:

1. Verify hash export, file tham chiếu và mã nguồn rồi restore baseline.
2. Verify hash train/validation/mapping so với dữ liệu đã dùng train baseline.
3. Nạp checkpoint strict, kiểm frozen embedding, Pearson và alpha 0.
4. Gọi `requires_grad_(False)` và `eval()` trên toàn bộ baseline. Dropout bị
   tắt ở cả train lẫn validation khi cache.
5. Duyệt train/validation không shuffle để lưu `h`, `z0`, `labels`, `ids`.
6. Tính lại pos_weight từ nhãn train và đối chiếu với baseline; tạo hai graph
   thật/xáo từ artifact Pearson đã lưu, không tính graph từ validation.
7. Tái lập predictions baseline trên validation và lưu kết quả xác minh.

Cache nằm ở:

```text
<OUTPUT_ROOT>/shared/train_cache.pt
<OUTPUT_ROOT>/shared/validation_cache.pt
```

Mỗi file chứa:

```python
{
    "features": ...,     # CPU float32, N x 768, không có gradient
    "base_logits": ...,  # CPU float32, N x 28, không có gradient
    "labels": ...,       # CPU float64, N x 28
    "ids": ...,
}
```

Hai cache khoảng 60–70 MB, cộng thêm các output nhánh. Cache ở eval mode là
lựa chọn có chủ đích của protocol: cùng một câu luôn có cùng features/logits
nền trong mọi run; không có dropout ngẫu nhiên của E2 xen vào so sánh nhánh.

Sau bước này, xem `baseline_verification.json` được in ra. Cần kiểm tra:

- `original_validation_macro_f1` là khoảng `0.6188777759` với input hiện tại.
- `cached_baseline_metrics.macro_f1` bằng hoặc rất gần điểm gốc.
- `max_probability_error <= 1e-4`; nếu vượt, runner dừng để kiểm tra.
- `changed_decisions_from_original` lý tưởng bằng 0. Các điểm sát threshold
  có thể đổi vì sai số số học/phần cứng. Nếu có, runner ghi rõ; toàn bộ phép
  so sánh mới dùng **cùng baseline cache**, không trộn điểm gốc với cache.
- `train_rows=16531`, `validation_rows=2066`, `hidden_size=768`, `num_labels=28`.

Manifest cache ghi hash các file, dữ liệu nguồn, checkpoint nền, source commit
và môi trường. Cache bị thay đổi hoặc dùng nhầm baseline sẽ bị từ chối khi train.

**Bước 4: chạy cell train nhánh.**

Công thức dùng đúng gated hiện tại:

```python
p0 = sigmoid(z0)
D = A * tanh(edge_weights)
message = p0 @ D.T
gate = sigmoid(h @ gate_weight.T + gate_bias)
z = z0 + gate * message  # alpha = 1
```

`h`, `z0` lấy từ cache và không đổi; chỉ ba tham số correction được truyền
cho optimizer. Mỗi run tạo nhánh mới với cạnh=0, gate=0,1. Runner kiểm đầu ra
khởi tạo bằng `z0` trên cả train và validation trước khi học.

Các run vòng đầu là:

| Graph | LR | Branch seed |
| --- | ---: | ---: |
| positive | 1e-4 | 42 |
| positive | 1e-3 | 42 |
| positive | 3e-3 | 42 |
| shuffled_positive | 1e-4 | 42 |
| shuffled_positive | 1e-3 | 42 |
| shuffled_positive | 3e-3 | 42 |

Hai graph ở cùng seed dùng cùng thứ tự minibatch. Validation không tính
gradient và không cập nhật tham số. Mỗi epoch in Macro-F1, số quyết định đổi
và độ lớn correction trung bình. Checkpoint tốt nhất được khôi phục trước
khi xuất metrics/predictions/diagnostics cuối của run.

Cell train không hỗ trợ tiếp tục một run bị ngắt hoặc train đè run đã có.
Nếu cần chạy lại sweep, tạo output/workspace mới bằng cell cấu hình. Nếu
cache đã hoàn tất, có thể chạy lại riêng cell cache để verify/reuse; đừng
đổi cấu hình train giữa chừng trong cùng output. Notebook dùng timestamp mới
mỗi lần chạy cell cấu hình, vì vậy đường dẫn cũ cần được giữ nếu chỉ muốn đọc
lại kết quả hoặc verify cache của lần cũ.

**Bước 5: đọc ba bảng trong cell kết quả.**

Bảng `results` có một dòng/run. Đọc các cột:

| Cột | Ý nghĩa |
| --- | --- |
| `macro_f1` | Điểm checkpoint được chọn của nhánh |
| `delta_macro_f1` | Điểm nhánh trừ chính baseline cache |
| `best_epoch` | Epoch được chọn theo validation |
| `changed_decisions` | Bao nhiêu quyết định nhãn khác baseline |
| `fixed_decisions` | Các quyết định baseline sai được sửa đúng |
| `broken_decisions` | Các quyết định baseline đúng bị sửa sai |
| `mean_abs_delta` | Độ lớn trung bình của correction logit |
| `gate_mean` | Gate trung bình ở checkpoint được chọn |

Giá trị F1 trong JSON/CSV là tỷ lệ 0–1. Chênh `0.001` tương ứng **0,1 điểm
phần trăm**, không phải 0,001 điểm phần trăm. Diagnostics chỉ đo tại checkpoint
tốt nhất; muốn biết nhánh về sau tăng mạnh hay overfit thì xem toàn bộ history.

Bảng `summary` gộp từng graph/LR qua các branch seed. Một seed thì std để
null/NaN; không có nghĩa kết quả không dao động. Bảng `paired` so graph thật
với xáo **cùng LR và seed**:

```python
positive_minus_shuffled = macro_f1_positive - macro_f1_shuffled
```

`selection.json` chọn baseline hoặc positive theo Macro-F1 trung bình; hòa
giữ baseline. Shuffled không là ứng viên cuối. File này cũng ghi
`positive_minus_matched_lr_shuffled` và `positive_minus_best_shuffled`: cần
đọc các đối chứng này trước khi kết luận correlation hữu ích, dù positive
có thể được chọn làm candidate chỉ vì hơn baseline một chút.

**Bước 6: dùng kết quả để quyết định có mở rộng hay không.**

| Quan sát | Hướng tiếp theo |
| --- | --- |
| Positive hơn baseline và shuffled, có lợi ích lặp lại | Xác nhận với thêm branch seed; nếu còn tín hiệu mới cân nhắc end-to-end với LR nhánh riêng |
| Positive và shuffled cùng tăng gần bằng nhau | Chưa chứng minh cấu trúc correlation thật hữu ích; xem đây là lợi ích của nhánh bổ sung nói chung |
| Correction lớn hơn nhưng F1 giảm | LR lớn đã tăng tác động, nhưng nhánh chưa sửa đúng; không coi mức correction lớn là thành công |
| Các nhánh vẫn không vượt baseline hoặc gần shuffled | Chưa có tín hiệu để mở rộng ngân sách cho công thức gated này |

Không đặt trước một mức F1 tăng được bảo đảm. Một seed, chênh rất nhỏ hoặc
một LR thắng đơn lẻ chỉ là tín hiệu khảo sát. Muốn kiểm tra thêm nhánh, chạy
sweep mới với `SEEDS=(42,43,44)`, gộp mean/std thay vì lấy seed cao nhất. Nếu
muốn kết luận về biến thiên encoder thì cần baseline độc lập theo từng seed
encoder; việc đó thuộc thực nghiệm xác nhận riêng.

**Bước 7: lưu output để phân tích tiếp.**

Save Version với output đầy đủ trên Kaggle, rồi tải cả thư mục:

```text
artifacts/experiments/E3_frozen_correction_probe/probe_<timestamp>/
  baseline_verification.json
  cache_manifest.json
  training_plan.json
  results.json / results.csv
  summary.json
  selection.json
  shared/
    train_cache.pt
    validation_cache.pt
    positive.pt / shuffled_positive.pt
    graphs.json
    label_mapping.json
    label_correlation.pt
    baseline_export_manifest.json
  runs/<graph>_lr_<lr>_seed_<seed>/
    best_correction.pt
    config.json
    history.json
    validation_metrics.json
    per_label_validation_metrics.json
    validation_predictions.jsonl
    diagnostics.json
```

`best_correction.pt` chỉ lưu nhánh và tham chiếu hash tới baseline/cache.
Giữ dataset baseline gốc để khôi phục mô hình đầy đủ. Notebook không đánh
giá test; các quyết định trong vòng này dựa trên validation đã dùng phát triển.

**Đã kiểm tra phần triển khai bằng fixture.**

Ngày 17/12/2026, 7 test qua: đóng băng và tắt dropout, công thức tương đương
gated hiện tại, gradient/cập nhật chỉ ở nhánh, giữ graph/cache, paired shuffle
tái lập, từ chối cache bị sửa, runner đính kèm khớp source, và chạy trọn luồng
prepare/train/export/load trên encoder nhỏ với hai LR × hai seed × hai graph.
Test fixture không phải bằng chứng tăng F1 trên dữ liệu thật.

Lệnh kiểm tra:

```bash
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p test_frozen_correction_probe.py -v
```
