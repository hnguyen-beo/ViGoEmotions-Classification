# E1_paper_s1 — ViSoBERT, Scenario 1

Baseline tái lập riêng từ [paper ViGoEmotions](https://aclanthology.org/2026.eacl-long.129.pdf)
và [notebook tác giả tại commit 09b082d](https://github.com/ricardo-tran/ViGoEmotions/blob/09b082d829920d08ab3c24535fbc730a5f377a14/model/ViSoBERT.ipynb).
Các file E1/E2 cũ và kết quả cũ được giữ nguyên.

## Chạy trên Kaggle

1. Đưa code mới lên nhánh `main` của repo. Notebook clone source từ GitHub
   vào `/tmp/E1_paper_s1_workspace/source`; môi trường Python cũng nằm trong `/tmp`,
   nên không được đóng gói vào Output.
2. Mở [notebook huấn luyện](../../notebooks/03a_training_baseline_paper_s1.ipynb),
   bật Internet và GPU, dùng **Add Input** để gắn Dataset chung của nhóm.
3. Sửa `DATA_DIR` ở mục 1 tới thư mục chứa trực tiếp 5 file đã chuẩn bị.
   Chỉnh `SEED`, `NUM_WORKERS` nếu cần, rồi chạy lần lượt các cell.
   Notebook tạo môi trường Python 3.11 bằng `uv`, cài thư viện rồi train 12 epoch.
4. Khi đã chốt cấu hình bằng validation, đặt `EVALUATE_TEST = True` ở mục 5.
   Kết quả test lưu trong `run_dir/test_evaluation/`.

Nếu chỉ muốn chuẩn bị dữ liệu, dùng
[notebook tiền xử lý](../../notebooks/02_preprocessing_paper_s1.ipynb).
Notebook 02 chạy độc lập trên Kaggle với CPU và Internet, không cần clone repo
hay gắn Input. Chấp nhận điều kiện truy cập tại
[uitnlp/vigoemotions](https://huggingface.co/datasets/uitnlp/vigoemotions), rồi tạo
Kaggle Secret tên `HF_TOKEN` có quyền đọc dataset và bật quyền truy cập secret
cho notebook. Trên máy cá nhân, dùng biến môi trường `HF_TOKEN`.
Notebook tải ba CSV từ HF tại revision cố định, đối chiếu SHA256 với CSV gốc,
tải ba từ điển từ commit tác giả và xuất JSONL + mapping + manifest tương thích
với notebook 03a. Không lưu token vào file đầu ra.

Để các thành viên chạy riêng với cùng dữ liệu, tạo một Kaggle Dataset chứa đúng
5 file: `train.jsonl`, `validation.jsonl`, `test.jsonl`, `label_mapping.json`,
`manifest.json` từ `data/processed_paper_s1`. Dataset private cần cấp quyền cho
từng thành viên ở phần Sharing của Dataset. Cả nhóm thống nhất cùng phiên bản
Dataset và mỗi người dùng **Add Input** để gắn vào notebook 03a của mình.
Cũng có thể gắn trực tiếp Output đã lưu của notebook 02.

Notebook 03a đọc trực tiếp `DATA_DIR` trong Input, không cần copy sang working.
Đặt đường dẫn filesystem, không phải URL Dataset; ví dụ:
`DATA_DIR = Path("/kaggle/input/ten-dataset-cua-nhom")`.
Nếu 5 file nằm trong thư mục con, thêm thư mục con vào đường dẫn này.
Notebook không tự dò Dataset, không tiền xử lý lại và không chạy smoke test.
Script train vẫn kiểm tra SHA256 của dữ liệu trước khi tải mô hình.
Để tạo lại dữ liệu, chạy notebook 02 hoặc `scripts/prepare_paper_s1.py` riêng.
Để chạy local, dùng các script ở phần tiếp theo.

Trên Kaggle, kết quả nằm trong `/kaggle/working/artifacts/experiments/E1_paper_s1/`.
Thư mục mỗi lần chạy có seed và thời gian, ví dụ `seed_42_20261211_120000`.
Repo clone và môi trường `.venv` nằm trong `/tmp/E1_paper_s1_workspace/`,
ngoài thư mục Output; chỉ lưu các artifact của thí nghiệm vào `/kaggle/working`.

## Chạy bằng script trong môi trường chung

Project dùng chung một bộ cấu hình uv ở thư mục gốc cho E1 mới và các thí nghiệm
E2/E3 dùng cùng nền tảng thư viện:

- `pyproject.toml`: Python 3.11/3.12 và các thư viện trực tiếp dùng chung.
- `uv.lock`: phiên bản đã khóa của cả thư viện trực tiếp và phụ thuộc gián tiếp,
  được tạo bằng `uv lock` và cần commit lên Git.
- `.python-version`: chọn Python 3.11 mặc định.

Chạy các lệnh sau từ thư mục gốc repo. `uv sync` tạo môi trường chung ở `.venv/`.
E2/E3 nên dùng cùng môi trường này, cùng dữ liệu và quy trình đánh giá khi so
sánh với E1 mới. Khi cần thêm thư viện cho E2/E3, cập nhật cấu hình và lockfile
chung; các cấu hình mô hình và kết quả thí nghiệm vẫn lưu riêng.

Môi trường Python 3.13 cũ trên máy đã được lưu tại `.venv-legacy-20261210/`,
kèm `requirements-backup.txt` để tham chiếu phiên bản. Đây là bản sao lưu;
các script kích hoạt có thể còn chứa đường dẫn `.venv` cũ. Không commit các
thư mục môi trường lên Git.

```bash
uv sync --locked
uv run --locked python scripts/prepare_paper_s1.py
uv run --locked python scripts/train_paper_s1.py --smoke-test
uv run --locked python scripts/train_paper_s1.py
```

Sau khi chốt cấu hình:

```bash
uv run --locked python scripts/evaluate_paper_s1.py \
  --run-dir artifacts/experiments/E1_paper_s1/seed_42
```

Notebook huấn luyện Kaggle hiện vẫn tạo môi trường riêng và cài bằng
`requirements-paper-s1.txt`, chưa đọc `uv.lock`. Hai file khai báo phải giữ
cùng các yêu cầu thư viện trực tiếp; dùng các lệnh uv ở trên nếu cần cài đúng
toàn bộ phiên bản trong lockfile. Notebook 02 cài riêng các thư viện tiền xử lý
trong kernel hiện tại, không cài PyTorch hoặc Transformers.

Hoặc tạo môi trường thủ công theo requirements như trước:

```bash
uv venv --python 3.11 /tmp/vigo-paper-s1-env
uv pip install --python /tmp/vigo-paper-s1-env/bin/python -r requirements-paper-s1.txt
/tmp/vigo-paper-s1-env/bin/python scripts/prepare_paper_s1.py
/tmp/vigo-paper-s1-env/bin/python scripts/train_paper_s1.py --smoke-test
/tmp/vigo-paper-s1-env/bin/python scripts/train_paper_s1.py
```

Sau khi chốt cấu hình:

```bash
/tmp/vigo-paper-s1-env/bin/python scripts/evaluate_paper_s1.py \
  --run-dir artifacts/experiments/E1_paper_s1/seed_42
```

Các script có `--help`, `--data-dir` và thư mục đầu ra riêng. Train/evaluate có
`--device`, `--local-files-only`. Nếu chạy lại, chọn `--output-dir` mới;
script từ chối ghi đè kết quả đã có. Có thể đổi seed bằng `--seed`.

Chế độ offline cho preprocessing:

```bash
/tmp/vigo-paper-s1-env/bin/python scripts/prepare_paper_s1.py --source-dir /path/to/original_csv
```

Thư mục nguồn phải có `train.csv`, `val.csv`, `test.csv` nguyên bản. SHA256 được
đối chiếu với nguồn tác giả, không chỉ so số lượng mẫu.

## Thiết lập tái lập

Cấu hình độc lập: [configs/e1_paper_s1.json](../../configs/e1_paper_s1.json).

| Thành phần | Thiết lập |
| --- | --- |
| Backbone | `uitnlp/visobert`, revision `196a62afad9cbe4f52a54aabad828b13f0eec59a` |
| Train / validation / test | 16.531 / 2.066 / 2.067, đúng ID và thứ tự CSV nguồn |
| Loại trùng | Không; giữ đủ mẫu theo tác giả |
| Chuẩn hóa | Đúng thứ tự hàm `clean_text` tại cell 15 |
| Emoji | Giữ dạng emoji; xử lý ký tự lặp như code gốc |
| Word segmentation | `pyvi.ViTokenizer.tokenize`, cell 31 |
| Subword tokenizer | `AutoTokenizer(..., use_fast=False)`, cell 28 |
| Max length / batch size | 200 / 32 |
| Head | `pooler_output` → dropout 0.2 → linear 28 nhãn |
| Encoder dropout | Hidden 0.1, attention 0.1 |
| Loss | BCEWithLogitsLoss, `pos_weight_i = (N - n_i) / n_i`, chỉ tính từ train |
| Dtype | Model float32; labels và pos_weight float64 như notebook gốc |
| Optimizer | AdamW, lr 5e-5, weight decay mặc định 0.01 |
| Scheduler | Linear, warmup 1 epoch, decay đến 0 |
| Gradient clipping | Norm 1.0 |
| Epoch | Đủ 12, không early stopping |
| Checkpoint | Validation macro F1 cao nhất; giữ checkpoint trước nếu hòa |
| Threshold | Cố định 0.5; không tìm threshold trên validation/test |
| Chỉ số | Macro/weighted/micro F1, precision/recall, subset accuracy, Hamming loss, F1 từng nhãn |

Mốc paper: development macro F1 **0.6233** (Bảng 3), test macro F1 **0.6150**
và weighted F1 **0.6326** (Bảng 4). So kết quả với đúng split. Đây là mốc tham
chiếu, không phải kết quả của lần chạy mới.

Ba file từ điển trong thư mục này là byte gốc tại cùng commit notebook:
`patterns.json`, `teencode4.txt`, `label_dict.json`. Nguồn và SHA256 nằm trong
[sources.json](sources.json). `emojis.json` không tham gia chuyển đổi ở Scenario 1.
Script chuẩn bị dữ liệu lấy CSV từ `corpus/` tại commit cố định; notebook 02 lấy
CSV từ Hugging Face và kiểm tra cùng SHA256. Notebook 03a dùng JSONL đã chuẩn bị
trong Dataset chung, không sử dụng JSONL đã loại trùng của E1 cũ.

## Những điểm được làm rõ khi tái lập

- Notebook tác giả không đặt seed rõ ràng. Bản này bổ sung seed 42 và seeded
  DataLoader để ghi nhận và chạy lại được; không khẳng định trùng trạng thái ngẫu nhiên gốc.
- Revision ViSoBERT được pin vào bản công khai trước thời điểm tác giả chạy notebook.
  Các commit main mới hơn được kiểm tra chỉ sửa README. Paper/notebook không pin
  revision backbone nên đây là lựa chọn để ổn định nguồn tải.
- `model_text` cache kết quả PyVi một lần thay vì gọi lại ở mỗi epoch; đầu vào
  tokenizer vẫn theo đúng chuỗi biến đổi của tác giả.
- Các quy tắc được giữ nguyên, kể cả thay thế từ điển tuần tự và xử lý emoji theo
  từng ký tự. Không tự thay bằng bộ chuẩn hóa “tốt hơn”, không dùng ViSoLex.
- Core requirements lấy từ output notebook: torch 2.6.0, Transformers 4.52.4,
  huggingface-hub 0.32.4, numpy 2.0.2, sklearn 1.6.1, emoji 2.14.1, pyvi 0.1.1.
  SentencePiece và công cụ hiển thị notebook là các dependency bổ sung.
  Transformers 5 có thể bỏ qua `use_fast=False`; code sẽ dừng thay vì dùng nhầm tokenizer.
- Lưu `state_dict` và metadata, thay vì pickle toàn bộ model như tác giả.
- Test có script riêng, chỉ tải checkpoint đã chọn bằng validation và giữ threshold 0.5.
  Không dùng kết quả test để chọn cấu hình.

## File và kết quả

```text
src/vigoemotions_classifications/paper_s1/   # pipeline mới
scripts/prepare_paper_s1.py                 # dữ liệu gốc → Scenario 1 + PyVi
scripts/train_paper_s1.py                   # huấn luyện và chọn checkpoint
scripts/evaluate_paper_s1.py                # checkpoint → đánh giá test
data/processed_paper_s1/                    # JSONL + manifest riêng, gitignored
artifacts/experiments/E1_paper_s1/           # kết quả riêng, gitignored
```

Mỗi run lưu config, label mapping, pos_weight, history, checkpoint, threshold,
validation metrics/predictions, per-label metrics, data manifest, code hashes,
git commit/status, environment và thời gian chạy. Bước test bổ sung metrics,
predictions, per-label metrics và hash checkpoint. Hash giúp truy vết đúng dữ liệu
và code thực chạy, kể cả source chưa commit.

Smoke test dùng một batch train và model riêng; không chạm test và không tạo kết
quả được trình bày như thực nghiệm đầy đủ. Bộ kiểm thử nằm trong
[tests/test_paper_s1.py](../../tests/test_paper_s1.py), chạy trong môi trường có dependencies:

```bash
PYTHONPATH=src uv run --locked python -m unittest discover -s tests -p test_paper_s1.py -v
```

Khi chọn E1 mới làm baseline chính, E2/E3 cần được chạy với cùng tiền xử lý,
split và quy trình huấn luyện chung đã chốt để so sánh đóng góp của từng head.
Giữ kết quả E1 cũ như một thực nghiệm riêng.
