# So sánh E2_paper_s1 mới, E1_paper_s1 mới và E2 cũ — 12/12/2026

**E2 mới cải thiện rõ so với E2 cũ, nhưng gần ngang E1 mới trên validation.** Macro-F1 của E2 mới là 61,75%, hơn E1 mới 0,11 điểm phần trăm; Micro-F1, weighted F1, subset accuracy và Hamming loss chưa tốt hơn E1. Một run seed 42 chưa đủ chứng minh semantic head tạo cải thiện ổn định.

## Nguồn và phạm vi

- E2 mới: output trong [notebook 03b](../../notebooks/03b_training_semantic_paper_s1.ipynb), run `seed_42_20261212_081511_573711`, hoàn tất trên Tesla T4 ngày 12/12/2026. Log đủ 12 epoch, subprocess trả mã 0, checkpoint chọn epoch 10. Cell test vẫn `EVALUATE_TEST=False`. Chưa có thư mục artifacts E2 tải về trong workspace.
- E1 mới: [notebook 03a](../../notebooks/03a_training_baseline_paper_s1.ipynb) và `artifacts/experiments/E1_paper_s1/seed_42_20261211_110723/`. Metrics notebook khớp JSON artifacts, chọn epoch 12. Macro-F1 hiện tại **0,6164242876**. Mốc 0,615776 trong báo cáo ngày 11/12 là một run notebook trước đó; không dùng mốc đó để thay cho run E1 hiện đang có.
- E2 cũ có output xác minh được: file local `/home/beo/Downloads/notebook573f158ca2.ipynb`, chạy ngày 09/12/2026, head dropout 0,2, LR 2e-5, train 13/30 epoch, best epoch 10. Bảng HTML báo cáo Macro-F1 **0,5506**, Micro-F1 **0,5703**, threshold **0,30**. Các giá trị này được notebook hiển thị 4 chữ số thập phân.
- Một mốc E2 cũ khác: markdown cell 7 tại `git show b3cac27:notebooks/03b_training_semantic.ipynb` ghi cấu hình gốc dropout 0,1 / LR 2e-5 có Macro-F1 **0,5537** sau chọn threshold. Đây là ghi chú lịch sử, chưa tìm thấy metrics/threshold gốc đầy đủ. Notebook lịch sử còn có log thử LR 1e-5 nhưng không có bảng kết quả cuối; không coi đó là một run đã xác minh hoàn chỉnh.
- E2 tổng thể được trích từ JSON in trong log nên giữ đủ độ chính xác. Per-label E2 được trích từ bảng HTML hiển thị 6 chữ số thập phân. Các log epoch E2/cũ làm tròn 4 chữ số thập phân. [JSON tổng hợp](comparison_summary_20261212.json) lưu hash các nguồn đã đọc; [CSV từng nhãn](per_label_comparison_20261212.csv) lưu số liệu đối chiếu.

## So sánh E2 mới với E1 mới

Các chỉ số trong bảng là %, chênh lệch là **điểm phần trăm**. Cả hai dùng threshold 0,5 cố định, seed 42, checkpoint theo validation Macro-F1.

| Chỉ số | E1 mới | E2 mới | E2 − E1 |
| --- | ---: | ---: | ---: |
| Macro-F1 ↑ | 61.64 | 61.75 | +0.11 |
| Micro-F1 ↑ | 63.00 | 62.75 | -0.25 |
| Weighted F1 ↑ | 62.87 | 62.85 | -0.02 |
| Macro precision ↑ | 59.63 | 57.60 | -2.03 |
| Macro recall ↑ | 64.06 | 67.12 | +3.06 |
| Subset accuracy ↑ | 27.11 | 25.75 | -1.36 |
| Hamming loss ↓ | 5.32 | 5.62 | +0.30 |

E2 tăng Macro-F1 rất nhỏ, weighted F1 gần như bằng nhau. Recall tăng **3,06 điểm** đi kèm precision giảm **2,03 điểm**, cho thấy đánh đổi giữa bắt được thêm nhãn đúng và dự đoán dương dư. Subset accuracy giảm **1,36 điểm**: ít câu được khôi phục đúng toàn bộ tập nhãn hơn. Hamming loss tăng **0,30 điểm**. Không dùng label accuracy 94,38% để nói 94,38% câu được phân loại đúng.

E1/E2 mới có cùng protocol theo cấu hình và script: Scenario 1 + PyVi, slow ViSoBERT tokenizer, max length 200, batch 32, LR 5e-5, BCE với pos_weight chỉ từ train, AdamW, warmup một epoch rồi linear decay, clipping 1,0 và đủ 12 epoch. E1 dùng linear head; E2 dùng E cố định, hai phép chiếu cosine, scale và bias. Cả hai fine-tune encoder văn bản từ pretrained. Support cả 28 nhãn khớp, cộng 3.958 nhãn dương trên validation.

Chưa tải artifacts E2 nên chưa thể đối chiếu trực tiếp manifest, ID/predictions, code hashes, state_dict và provenance của hai run. Cùng đường dẫn Dataset hoặc cùng support chưa chứng minh toàn bộ dữ liệu giống từng byte. Vì vậy đây là so sánh metrics theo notebook và protocol triển khai, chưa phải kiểm toán đầy đủ hai run. Chưa thể làm kiểm định theo cặp hoặc phân tích lỗi từng câu với E2.

## So với E2 cũ

| Run | Threshold báo cáo | Validation Macro-F1 (%) | Validation Micro-F1 (%) |
| --- | ---: | ---: | ---: |
| E2 cũ, dropout 0,2, notebook tải về | 0,30, chọn trên validation | 55,06 | 57,03 |
| E2 cũ, dropout 0,1, ghi chú lịch sử | Đã chọn, chưa có giá trị gốc | 55,37 | Chưa có |
| E1 mới | 0,50 cố định | 61,64 | 63,00 |
| E2 mới | 0,50 cố định | 61,75 | 62,75 |

E2 mới tăng **6,69 điểm Macro-F1** và **5,72 điểm Micro-F1** so với notebook E2 cũ dropout 0,2. Nếu đối chiếu mốc ghi chú 55,37%, mức tăng Macro-F1 là **6,38 điểm**. Không trộn hai run E2 cũ thành một kết quả.

Đây là cải thiện của **toàn pipeline**, chưa thể quy riêng cho mô tả nhãn: bản cũ dùng tiền xử lý NFC/strip không PyVi, CLS thô, max length 128, batch 16, LR 2e-5, BCE không pos_weight, trainer không scheduler/clipping, early stopping và chọn threshold trên validation. Bản mới đổi sang protocol Scenario 1, pooler_output, mô tả/embedding v1 mới, backbone revision đã pin khác và lịch train chung với E1. Dữ liệu cũ cũng loại một mẫu train; bản mới giữ đủ split gốc. Không so trực tiếp độ lớn BCE cũ với BCE mới có pos_weight.

## Từng nhãn: E2 mới − E1 mới

Có **13 nhãn tăng và 15 nhãn giảm F1**. Các thay đổi đáng chú ý:

| Nhãn | Support | E1 F1 (%) | E2 F1 (%) | Chênh lệch (điểm) |
| --- | ---: | ---: | ---: | ---: |
| approval | 119 | 63.29 | 69.08 | +5.79 |
| joy | 168 | 59.69 | 62.72 | +3.04 |
| relief | 58 | 54.55 | 57.36 | +2.82 |
| disapproval | 123 | 39.53 | 42.28 | +2.76 |
| admiration | 107 | 57.00 | 59.49 | +2.49 |
| pride | 87 | 72.83 | 67.72 | -5.11 |
| nervousness | 109 | 54.46 | 51.18 | -3.28 |
| caring | 131 | 67.87 | 65.23 | -2.64 |
| disappointment | 211 | 52.80 | 50.22 | -2.59 |
| optimism | 122 | 69.05 | 66.67 | -2.38 |

Các nhãn E2 còn yếu gồm `neutral` (40,20%), `disapproval` (42,28%), `excitement` (47,12%), `realization` (48,80%). Các nhãn mạnh gồm `gratitude` (81,41%), `embarrassment` (75,96%) và `remorse` (75,00%). Không có per-label đầy đủ từ run E2 cũ tải về vì `SHOW_PER_LABEL=False`.

## Diễn biến train và thời gian

E2 mới đạt Macro-F1 cao nhất ở epoch **10: 61,75%**. Epoch 11/12 lần lượt khoảng 61,57% / 61,61%; checkpoint epoch 10 được chọn đúng tiêu chí. Validation loss thấp nhất ở epoch 2 (0,6341), sau đó tăng tới 0,9657 ở epoch 12 trong khi train loss giảm từ 0,9977 xuống 0,0949. Đây là dấu hiệu độ tự tin trên validation xấu đi theo BCE; F1 vẫn tăng tới epoch 10 vì F1 phụ thuộc quyết định tại threshold. E1 cũng có xu hướng tương tự. Không đổi sang chọn epoch 2 bằng loss sau khi đã chốt tiêu chí Macro-F1.

Cell train E1 mất **6.503,08 giây** (~1 giờ 48 phút 23 giây); cell train E2 mất **7.151,45 giây** (~1 giờ 59 phút 11 giây), dài hơn **10 phút 48 giây**, khoảng **10,0%**. Cùng nguồn đo metadata Papermill của cell train, gồm cả tải model và xuất artifacts, không chỉ thời gian optimizer. E1 runtime.json đo riêng fit là 6.479,32 giây; chưa có runtime.json E2 để so trực tiếp phần fit. Không suy ra toàn bộ chênh lệch thời gian đều do semantic head.

![Đường cong Macro-F1 và thay đổi F1 từng nhãn](comparison_20261212.png)

## Hướng tiếp theo

1. Giữ kết luận hiện tại: E2 mới tốt hơn các mốc E2 cũ, gần ngang E1 mới; chưa có bằng chứng vượt E1 ổn định. Nếu mục tiêu là Macro-F1, mức tăng quan sát được là 0,11 điểm, cần nhiều seed để đánh giá.
2. Lưu trọn artifacts E2 gồm checkpoint, predictions, config, manifest, history, environment và provenance, rồi đối chiếu với E1 trước khi công bố kết quả. Notebook đã chạy là bằng chứng metrics, không thay thế checkpoint.
3. Khi đã chốt cấu hình bằng validation, đánh giá test cho cả E1/E2 với checkpoint đã chọn và threshold 0,5. Không tìm epoch/threshold theo test.
4. Nếu nghiên cứu tiếp đóng góp của label semantics, so E2 với embedding ngẫu nhiên cố định cùng head/protocol và dùng cùng danh sách seed cho E1/E2. Không quy chênh lệch hiện tại riêng cho ngữ nghĩa mô tả.
