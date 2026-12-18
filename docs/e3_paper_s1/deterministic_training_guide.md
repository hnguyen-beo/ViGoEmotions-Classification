# Chạy E2 và E3 α = 0 với deterministic algorithms

Áp dụng cho các lượt train mới sau thay đổi ngày 18/12/2026. Giữ nguyên dữ liệu,
embedding `descriptions_v1.pt`, backbone, loss và siêu tham số. Không cần tạo lại E.
Kết quả cũ vẫn là kết quả của protocol trước thay đổi này.

## Những gì code đã thiết lập

- Entry point train đặt `CUBLAS_WORKSPACE_CONFIG=:4096:8` trước khi import PyTorch.
- `set_seed()` dùng chung bật `torch.use_deterministic_algorithms(True, warn_only=False)`,
  đặt seed Python/NumPy/PyTorch, bật cuDNN deterministic và tắt benchmark.
- Nếu CUDA đã khởi tạo mà chưa có cấu hình cuBLAS, code yêu cầu khởi động lại process/kernel.
- `environment.json` của mỗi run ghi thiết lập thực tế trong `reproducibility`.
- Runner E3 ghi protocol vào ablation manifest; không nhận baseline thiếu/sai
  thiết lập deterministic và không tiếp tục output có kế hoạch cũ.

Một số phép toán deterministic có thể chậm hơn. Nếu PyTorch báo một phép toán
không hỗ trợ deterministic, giữ nguyên lỗi để xác định phép toán; không chuyển
sang `warn_only=True` rồi coi kết quả là đã kiểm chứng.

## Chạy trên Kaggle bằng notebook

1. Đưa source đã sửa lên branch/tag của repository mà notebook tải về. Đặt
   `REPO_REF` của các notebook về cùng phiên bản đó, giữ nguyên phiên bản trong
   suốt thí nghiệm. E2 dùng branch/tag vì cell clone hiện dùng `--branch`; E3
   còn hỗ trợ commit SHA. Notebook tải source từ GitHub, không tự lấy bản sửa local.
2. Bắt đầu session mới, cùng loại GPU và thư viện cho mọi run. Chọn GPU T4 và
   bật Internet; mount dataset có train/validation/manifest/mapping và E đã xác minh.
3. Chạy `notebooks/03c_training_correlation_graph.ipynb` từ đầu:
   `STAGE="graph"`, `SEEDS=(42,)`, `BASELINE_SOURCE=None`.
   Notebook đặt biến cuBLAS trong `run_env`, tạo correlation train-only, rồi
   tự kiểm tra 4 bước E2 với E3 α = 0 trước khi train ablation.
   Phải thấy `PASS`; báo cáo nằm ở `OUTPUT_ROOT/alpha_zero_parity.json`.
4. Nếu cần E2 train riêng để kiểm chứng đủ 12 epoch, chạy
   `notebooks/03b_training_semantic_paper_s1.ipynb` với cùng `REPO_REF`, seed 42,
   dữ liệu, embedding và GPU. Notebook này cũng đã được cập nhật deterministic.
   Baseline stage graph chính là đối chứng E3 residual α = 0.
5. Sau khi chọn graph, chạy `notebooks/03c_training_correlation_head.ipynb`.
   Điền `BASELINE_SOURCE = Path("/kaggle/input/.../graph_<lượt-mới>")` trỏ tới
   output graph deterministic vừa tạo, hoặc thư mục `runs/baseline_seed_42`
   của output đó. Không dùng baseline tải về từ lượt chạy cũ.

Các output đã hiển thị trong notebook trước lần sửa thuộc các lượt chạy cũ.
Chạy lại toàn bộ để tạo kết quả mới. Mỗi notebook tạo tên run/output mới;
E2 cũng dùng workspace mới để tránh checkout cache từ lần chạy trước.

Kiểm tra 4 bước chỉ phát hiện lỗi ở các bước đó; không chứng minh toàn bộ
12 epoch đều giống nhau. Các run train đầy đủ vẫn khởi tạo mới, không tiếp tục
từ mô hình dùng trong kiểm tra ngắn. Test giữ tắt trong các bước trên.

## Chạy bằng terminal từ thư mục repository

Dùng môi trường khóa phiên bản của dự án (`uv sync --locked --python 3.11`).
Ví dụ sau dùng dữ liệu local; nếu chạy trên Kaggle, đổi hai đường dẫn đầu vào
sang đường dẫn mount. Giữ cùng giá trị cho cả hai lượt train.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
DATA_DIR=data/processed_paper_s1
EMBEDDINGS_PATH=artifacts/label_embeddings/E2_paper_s1/descriptions_v1.pt
CORRELATION_PATH=artifacts/label_correlations/E3_paper_s1/pearson_train_v1.pt
```

Nếu chưa có correlation đúng dữ liệu train hiện tại, tạo một lần:

```bash
.venv/bin/python -B scripts/build_label_correlation_paper_s1.py \
  --train-path "$DATA_DIR/train.jsonl" \
  --mapping-path "$DATA_DIR/label_mapping.json" \
  --manifest-path "$DATA_DIR/manifest.json" \
  --output-path "$CORRELATION_PATH"
```

Kiểm tra ngắn (không lưu checkpoint, không đọc validation/test):

```bash
.venv/bin/python -B scripts/check_e2_e3_determinism_paper_s1.py \
  --data-dir "$DATA_DIR" --embeddings-path "$EMBEDDINGS_PATH" \
  --correlation-path "$CORRELATION_PATH" \
  --seed 42 --num-workers 2 --device cuda --steps 4 \
  --output-path artifacts/experiments/deterministic/alpha_zero_parity.json
```

Lệnh kiểm tra so sánh hash trọng số khởi tạo, trạng thái RNG, embedding, ID batch,
logits, loss, gradient trước clipping và trọng số sau từng lần cập nhật AdamW.
Mỗi mô hình chạy lần lượt trên GPU để không cần giữ cả hai trên GPU cùng lúc.
Nếu lệch, lệnh trả lỗi và báo trường bị lệch; xem JSON nếu đã chỉ định output.

Khi thấy `PASS`, chạy hai lượt đầy đủ bằng cùng code và môi trường:

```bash
.venv/bin/python -B scripts/train_e2_paper_s1.py \
  --data-dir "$DATA_DIR" --embeddings-path "$EMBEDDINGS_PATH" \
  --seed 42 --num-workers 2 --device cuda \
  --output-dir artifacts/experiments/deterministic/E2_seed_42

.venv/bin/python -B scripts/train_e3_paper_s1.py \
  --data-dir "$DATA_DIR" --embeddings-path "$EMBEDDINGS_PATH" \
  --correlation-path "$CORRELATION_PATH" \
  --correlation-head embedding_residual --correlation-graph signed --alpha 0 \
  --seed 42 --num-workers 2 --device cuda \
  --output-dir artifacts/experiments/deterministic/E3_alpha_0_seed_42
```

Các đường dẫn output phải mới hoặc rỗng. Đổi tên khi chạy lần khác; không ghi
đè artifact cũ. E3 mặc định là gated/α = 1 nên phải giữ các cờ head/graph/alpha
trong lệnh đối chứng trên.

Sau train có thể đối chiếu như sau (chỉ dành cho hai output terminal trên):

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import torch

root = Path('artifacts/experiments/deterministic')
e2, e3 = root / 'E2_seed_42', root / 'E3_alpha_0_seed_42'
assert json.loads((e2 / 'history.json').read_text()) == json.loads((e3 / 'history.json').read_text()), 'History differs'
a = torch.load(e2 / 'best_model.pt', map_location='cpu', weights_only=True, mmap=True)
b = torch.load(e3 / 'best_model.pt', map_location='cpu', weights_only=True, mmap=True)
different = [key for key in a if key not in b or not torch.equal(a[key], b[key])]
assert not different, f'Shared state differs: {different}'
print('PASS: full histories and all E2 state tensors match E3 alpha=0.')
PY
```

Không so SHA256 của cả file checkpoint: E3 có thêm buffer correlation/alpha.
So các tensor chung như trên. Nếu lệch, giữ artifact để kiểm tra, không thay
đổi ngưỡng sai số để biến kiểm tra thành PASS.

Khi thử E3 α > 0, giữ cùng protocol deterministic, nhưng không yêu cầu nó cho
kết quả giống E2. Dùng nhiều seed cho so sánh chất lượng sau bước xác minh này.

Tham khảo: [PyTorch 2.6 reproducibility](https://docs.pytorch.org/docs/2.6/notes/randomness.html)
và [deterministic algorithms](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html).
PyTorch không bảo đảm tái lập tuyệt đối giữa các phần cứng hoặc phiên bản khác nhau.
