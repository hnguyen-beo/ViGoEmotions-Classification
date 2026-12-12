# So sánh E1_paper_s1 mới với E1 cũ — 11/12/2026

Baseline mới đạt validation macro F1 **61,58%**, tăng **6,87 điểm phần trăm** so với kết quả E1 cũ sau chọn threshold (**54,71%**). Có **25/28 nhãn tăng F1**. Đây là cải thiện của toàn bộ pipeline; các lần chạy thay đổi đồng thời tiền xử lý, head, loss và lịch huấn luyện nên chưa thể quy mức tăng cho một thành phần.

## Nguồn và phạm vi

- Mới: output đã lưu trong [notebook 03a](../../notebooks/03a_training_baseline_paper_s1.ipynb), run `seed_42_20261211_064143`. Notebook hoàn tất ngày 11/12/2026, tổng thời gian Papermill khoảng 1 giờ 57 phút 43 giây, gồm cài môi trường và hiển thị kết quả.
- Cũ: commit `890524f` (`Record E1 baseline notebook and validation results`), các file `config.json`, `history.json`, `validation_metrics.json`, `per_label_metrics.json`, `thresholds.json` trong `artifacts/experiments/E1/seed_42/`, cùng notebook `03a_training_baseline.ipynb`. Các file này đã bị xóa ở commit sau, nhưng vẫn đọc được bằng `git show 890524f:<path>`.
- Phân tích cấu hình dựa trên source hiện tại và source cũ ở commit trên. Source Kaggle của run mới được clone từ nhánh mặc định; notebook tải về không chứa `git_commit.txt`/`code_sha256.json` của run để xác minh đầy đủ snapshot đã chạy.
- Kết quả mới **chỉ là validation**; cell test đặt `EVALUATE_TEST = False`. Thư mục local `artifacts/experiments/E1_paper_s1/` hiện chỉ có `.gitignore`, chưa có checkpoint/predictions/run metadata tải về.
- Số mẫu validation là 2.066 theo dữ liệu dự án; support của cả 28 nhãn trong hai lần chạy khớp nhau. Điều này hỗ trợ đối chiếu phân bố nhãn, nhưng chưa thay thế kiểm tra ID và hash của chính dữ liệu Kaggle ở hai run.

## Kết quả tổng thể

Đơn vị: %; cột chênh lệch là điểm phần trăm. Kết quả cũ dùng threshold **0,25 được chọn trên validation**, mới dùng **0,5 cố định**.

| Chỉ số | E1 cũ | E1_paper_s1 mới | Chênh lệch |
| --- | ---: | ---: | ---: |
| Macro F1 ↑ | 54.71 | 61.58 | +6.87 |
| Micro F1 ↑ | 57.16 | 63.01 | +5.85 |
| Weighted F1 ↑ | 56.80 | 62.83 | +6.03 |
| Macro precision ↑ | 55.31 | 59.71 | +4.40 |
| Macro recall ↑ | 55.38 | 63.86 | +8.48 |
| Subset accuracy ↑ | 23.48 | 27.01 | +3.53 |
| Hamming loss ↓ | 6.04 | 5.30 | -0.74 |

Weighted F1 cũ không có trong `validation_metrics.json`; bảng tính lại từ F1 và support từng nhãn bằng `sum(F1_i × support_i) / sum(support_i)`. Các chỉ số khác lấy trực tiếp từ output hoặc JSON gốc.

Ở cùng threshold 0,5, checkpoint epoch 7 của E1 cũ đạt macro F1 **53,49%** (history), còn mới đạt **61,58%**, chênh **8,09 điểm**. Không trộn con số 53,49% trước chọn threshold với 54,71% sau chọn threshold.

Recall trung bình tăng **8,48 điểm**, precision cũng tăng **4,40 điểm** so với kết quả cũ đã chọn threshold. Điều này cho thấy cải thiện không chỉ đến từ việc dự đoán nhiều nhãn hơn. Subset accuracy tăng từ 23,48% lên 27,01%: khoảng 27% câu được dự đoán đúng toàn bộ tập nhãn, nên đây vẫn là bài toán khó.

`average_label_accuracy = 94,70%` của bản mới không có nghĩa 94,70% câu được phân loại đúng. Phép đo này đếm cả các nhãn âm dự đoán đúng. Với tổng support 3.958 trên 2.066 × 28 quyết định, dự đoán mọi nhãn là âm đã đạt khoảng **93,16%** label accuracy nhưng F1 bằng 0; nên dùng F1 và subset accuracy để diễn giải chất lượng.

## Khác biệt cấu hình

| Thành phần | E1 cũ | E1_paper_s1 mới |
| --- | --- | --- |
| Seed / backbone | 42 / ViSoBERT | 42 / ViSoBERT |
| Backbone revision | Không pin | Pin `196a62a…` |
| Tiền xử lý | NFC + strip; giữ đặc trưng mạng xã hội, không PyVi | Quy tắc Scenario 1 của tác giả + PyVi; giữ emoji |
| Số mẫu train theo báo cáo dữ liệu | 16.530, loại 1 mẫu trùng (`1698`) | 16.531, giữ split gốc |
| Đầu vào head | Token đầu của `last_hidden_state` | `pooler_output` |
| Head dropout | 0,1 | 0,2 |
| Tokenizer | AutoTokenizer, không ép slow | `use_fast=False` |
| Max length | 128 | 200 |
| Batch size | 16 | 32 |
| Learning rate | 2e-5 | 5e-5 |
| Loss | BCEWithLogitsLoss không trọng số | BCEWithLogitsLoss, `pos_weight_i=(N−n_i)/n_i` từ train |
| Scheduler / clipping | Không có trong trainer cũ | Linear, warmup 1 epoch / norm 1,0 |
| Epoch | Tối đa 30; dừng ở 10, patience 3 | Chạy đủ 12 |
| Checkpoint tốt nhất | Epoch 7 | Epoch 12 |
| Threshold báo cáo | 0,25 sau tìm trên validation | 0,5 cố định |

`pos_weight` và tiền xử lý là các giả thuyết hợp lý cho việc tăng recall ở nhiều nhãn; chưa có ablation để xác nhận đóng góp riêng. Không thể kết luận chỉ đổi head hoặc chỉ đổi loss sẽ tạo ra toàn bộ mức tăng 6,87 điểm. Cùng seed cũng không làm hai lần chạy có cùng trạng thái ngẫu nhiên khi kiến trúc, batch và thư viện khác nhau.

## Diễn biến huấn luyện mới

Các giá trị theo epoch dưới đây được trích từ log đã làm tròn trong notebook.

| Epoch | Train loss | Validation loss | Macro F1 (%) | Weighted F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.9596 | 0.7210 | 43.30 | 46.24 |
| 2 | 0.5920 | 0.6271 | 45.98 | 49.71 |
| 3 | 0.4002 | 0.6608 | 52.25 | 55.28 |
| 4 | 0.2873 | 0.6911 | 55.60 | 57.66 |
| 5 | 0.2157 | 0.7791 | 57.36 | 58.94 |
| 6 | 0.1632 | 0.8848 | 59.69 | 61.24 |
| 7 | 0.1233 | 0.9420 | 60.14 | 61.59 |
| 8 | 0.0920 | 1.0699 | 60.60 | 62.01 |
| 9 | 0.0688 | 1.0987 | 61.21 | 62.72 |
| 10 | 0.0525 | 1.1922 | 61.57 | 62.81 |
| 11 | 0.0421 | 1.2390 | 61.49 | 62.73 |
| 12 | 0.0355 | 1.2634 | 61.58 | 62.83 |

Validation loss thấp nhất ở epoch 2 (**0,6271**), rồi tăng lên **1,2634**, trong khi train loss giảm từ **0,9596** xuống **0,0355**. Đây là dấu hiệu phù hợp với overfitting theo loss và có thể có dự đoán sai ngày càng tự tin. Chưa có probabilities để đo calibration hay xác định các mẫu gây tăng loss.

F1 dùng quyết định sau threshold, còn BCE phạt độ tự tin của từng dự đoán; hai chỉ số có thể đi khác chiều. Vì tiêu chí đã chốt là validation macro F1, chọn epoch 12 là đúng quy trình. Không nên chuyển sang chọn epoch 2 chỉ vì loss thấp hơn nếu mục tiêu vẫn là F1.

F1 gần bão hòa ở epoch 10–12: **61,57 → 61,49 → 61,58%**; epoch 12 chỉ hơn epoch 10 khoảng **0,01 điểm** theo log làm tròn. Best epoch nằm ở epoch cuối chưa đủ chứng minh cần train thêm. Chưa có nhiều seed để đánh giá độ ổn định hoặc ý nghĩa thống kê của chênh lệch.

## Kết quả từng nhãn

Các giá trị mới được đọc từ bảng notebook hiển thị 6 chữ số thập phân, vì vậy bảng này có sai số làm tròn rất nhỏ; không phải file per-label gốc tải riêng.

| Nhãn | Support | F1 cũ (%) | F1 mới (%) | Chênh lệch (điểm) |
| --- | ---: | ---: | ---: | ---: |
| admiration | 107 | 39.74 | 55.84 | +16.10 |
| excitement | 91 | 32.93 | 47.13 | +14.20 |
| disapproval | 123 | 27.39 | 40.48 | +13.09 |
| confusion | 89 | 42.79 | 55.72 | +12.94 |
| nervousness | 109 | 42.93 | 55.36 | +12.43 |
| remorse | 96 | 63.28 | 75.00 | +11.72 |
| surprise | 87 | 44.74 | 55.81 | +11.08 |
| neutral | 94 | 31.58 | 41.88 | +10.31 |
| disappointment | 211 | 42.92 | 52.34 | +9.41 |
| relief | 58 | 46.62 | 54.55 | +7.93 |
| optimism | 122 | 61.41 | 69.05 | +7.64 |
| caring | 131 | 60.29 | 67.88 | +7.59 |
| pride | 87 | 65.03 | 72.41 | +7.38 |
| realization | 96 | 42.21 | 48.94 | +6.73 |
| annoyance | 331 | 55.48 | 61.75 | +6.27 |
| disgust | 164 | 47.92 | 53.57 | +5.65 |
| desire | 102 | 50.66 | 56.19 | +5.54 |
| grief | 97 | 60.61 | 65.42 | +4.81 |
| curiosity | 112 | 61.75 | 66.09 | +4.34 |
| love | 148 | 67.75 | 71.97 | +4.22 |
| approval | 119 | 60.43 | 64.13 | +3.71 |
| anger | 185 | 56.54 | 59.63 | +3.09 |
| joy | 168 | 56.92 | 59.69 | +2.76 |
| amusement | 327 | 70.07 | 72.63 | +2.56 |
| sadness | 354 | 70.48 | 72.50 | +2.02 |
| fear | 117 | 73.21 | 73.17 | -0.04 |
| gratitude | 96 | 81.87 | 81.44 | -0.42 |
| embarrassment | 137 | 74.35 | 73.61 | -0.74 |

Mức tăng lớn tập trung ở nhiều nhãn trước đó có F1 thấp: `admiration`, `excitement`, `disapproval`, `confusion`, `nervousness`. Chẳng hạn recall `admiration` tăng từ **28,04%** lên **51,40%**, dù precision giảm từ **68,18%** xuống **61,11%**. Nhãn `remorse` tăng recall từ **58,33%** lên **78,13%**, đồng thời precision cũng tăng.

Ba nhãn giảm nhẹ là `embarrassment` (−0,74 điểm), `gratitude` (−0,42) và `fear` (−0,04). Các nhãn mạnh nhất của bản mới gồm `gratitude` (81,44%), `remorse` (75,00%), `embarrassment` (73,61%) và `fear` (73,17%).

Các nhãn vẫn yếu gồm `disapproval` (40,48%), `neutral` (41,88%), `excitement` (47,13%) và `realization` (48,94%). Chúng là nơi hợp lý để ưu tiên đọc lỗi. Chưa có predictions nên chưa xác định được các cặp nhãn hay nhầm, lỗi do ngữ cảnh, hay lỗi annotation cụ thể.

## Đối chiếu paper

[Paper ViGoEmotions, Bảng 3 và 4](https://aclanthology.org/2026.eacl-long.129.pdf) báo cáo ViSoBERT Scenario 1: development macro F1 **62,33%**, test macro F1 **61,50%**, test weighted F1 **63,26%**.

So đúng split, kết quả validation mới **61,58%** thấp hơn development của paper khoảng **0,75 điểm phần trăm**. Có thể mô tả là gần mốc development đã công bố; chưa đủ cơ sở nói tái lập đúng tuyệt đối hoặc khoảng cách có ý nghĩa thống kê. Không dùng 61,58% validation để tuyên bố vượt 61,50% test của paper.

## Lưu ý về dữ liệu local

Pipeline mới chủ đích giữ đủ split gốc để đối chiếu tác giả. Kiểm tra bổ sung trên `data/processed_paper_s1/` local cho thấy sau xử lý vẫn có đầu vào giống nhau giữa các split:

| Chuỗi so sánh | Cặp split | Số chuỗi chung khác nhau | Số mẫu ở split đánh giá có chuỗi chung |
| --- | --- | ---: | ---: |
| `text` | Train–validation | 11 | 12 |
| `text` | Train–test | 11 | 14 |
| `model_text` (sau PyVi) | Train–validation | 12 | 13 |
| `model_text` (sau PyVi) | Train–test | 13 | 16 |

Đây là trùng chuỗi **sau biến đổi**, không phải số trùng raw text. Không thể dùng bảng này để quy mức tăng F1 cho trùng dữ liệu. Các con số mô tả dữ liệu local; cần đối chiếu manifest của run Kaggle để xác nhận cùng dữ liệu. Khi báo cáo benchmark theo split gốc, nêu rõ giữ split gốc; nếu làm thêm thực nghiệm loại trùng theo đầu vào mô hình, tách thành một protocol riêng và áp dụng đồng nhất cho mọi mô hình.

## Đề xuất cho thí nghiệm tiếp theo

1. Dùng E1_paper_s1 làm baseline chính cho nhánh thí nghiệm bám theo Scenario 1. Giữ E1 cũ như một thực nghiệm riêng.
2. Lưu trọn run Kaggle gồm `best_model.pt`, `history.json`, validation predictions/metrics, manifest, config, environment và metadata code. Notebook một mình chưa đủ chạy lại đánh giá checkpoint ở máy này.
3. Khi đã chốt cấu hình, đánh giá test bằng checkpoint đã chọn, threshold 0,5; không dùng test để chọn threshold hoặc epoch. Nếu còn phiên Kaggle có run, chỉ cần chạy cell test sau khi bật cờ, không cần chạy lại toàn notebook để train lại.
4. E2/E3 cần cùng dữ liệu Scenario 1, revision, ngân sách huấn luyện, tiêu chí chọn checkpoint và quy tắc threshold. Kết quả E2/E3 dùng pipeline cũ cần chạy lại trước khi suy luận đóng góp của head.
5. Đánh giá thêm nhiều seed và đọc lỗi của các nhãn yếu. Nếu muốn biết thành phần nào tạo cải thiện, chạy ablation thay từng thành phần với các điều kiện khác cố định.
