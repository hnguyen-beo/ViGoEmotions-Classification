**Rà soát artifact E3 stage head — 17/12/2026**

Đã kiểm tra trực tiếp bộ output `head_20261215_165042_059648`, đối chiếu
predictions, checkpoint, provenance và mã nguồn, rồi thực hiện ablation trên
validation. Kết luận: lượt chạy hợp lệ; nhánh gated có học và có lợi ích trực
tiếp nhỏ trên checkpoint của nó, nhưng mô hình hoàn chỉnh chưa vượt baseline
hoặc đối chứng shuffled. Chưa có bằng chứng để chọn gated thay baseline.

Đầu vào: [output stage head](../../artifacts/experiments/E3_v2_paper_s1/head_20261215_165042_059648/).
Số liệu máy đọc được, mảng logits/features, scripts tái lập và hình PNG/PDF nằm
trong [thư mục phân tích](../../artifacts/analysis/E3_head_20261215_165042_059648/).
Phân tích chỉ dùng validation; không huấn luyện thêm và không đánh giá test.

**Tính hợp lệ của lượt chạy đã được xác minh.**

- Cả bốn run có đủ checkpoint và 2.066 predictions × 28 nhãn, đúng ID/thứ tự
  và nhãn thật của validation local. Predictions nhị phân khớp threshold 0,5.
- 89 file được khai báo trong các export manifest và 24 tham chiếu file Git
  khớp SHA256. Code hashes của cả bốn run khớp mã hiện tại. Toàn thư mục output
  có 105 file; con số 89 chỉ tính file kết quả nằm trong manifest từng run.
- Các metric tổng hợp tính lại từ predictions khớp JSON đã lưu, sai số dưới
  `1e-12`; checkpoint SHA256 khớp bảng ablation. Các run đều có đủ 12 epoch và
  best epoch khớp giá trị Macro-F1 cao nhất trong history.
- Hash train, validation và mapping local khớp manifest. Metadata Pearson ghi
  train-only, 16.531 mẫu; `train_sha256` khớp dữ liệu train local.
- Frozen embedding, normalized Pearson, alpha và effective graph trong từng
  checkpoint khớp artifact/config. Graph gated có 156 cạnh có hướng, không có
  self-loop; hàng neutral bằng 0. Edge weights ngoài mặt nạ vẫn bằng 0.
- Baseline dùng lại checkpoint stage graph với SHA256
  `a00acb37ebed7a75bb2c4e7d82708ee5ca134b747c28a6351dad63bffcff4076`.
- `positive` là lựa chọn tốt nhất trong ba graph residual ở stage graph trước,
  dù baseline vẫn thắng stage đó. `TOP_K=3` không lọc cạnh khi graph là
  `positive`; config resolved đặt `correlation_top_k=null` đúng quy định.

Chi tiết: [integrity_and_metrics.json](../../artifacts/analysis/E3_head_20261215_165042_059648/integrity_and_metrics.json)
và [frozen_buffers_audit.json](../../artifacts/analysis/E3_head_20261215_165042_059648/frozen_buffers_audit.json).

**Baseline vẫn là cấu hình được chọn theo validation.**

Các giá trị F1 dưới đây biểu diễn theo phần trăm. Chênh lệch tính bằng điểm
phần trăm, dùng predictions Kaggle gốc cho mọi mô hình.

| Mô hình | Best epoch | Macro-F1 (%) | Δ Macro-F1 với baseline | Micro-F1 (%) | Weighted-F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline, alpha 0 | 10 | 61,8878 | — | 62,9038 | 62,9975 |
| Positive residual, alpha 0,1 | 12 | 61,5549 | −0,3329 | 62,6314 | 62,6972 |
| Gated + positive, alpha 1 | 11 | 61,6907 | −0,1971 | 62,7406 | 62,7512 |
| Gated + shuffled positive, alpha 1 | 10 | 61,7006 | −0,1872 | 62,5875 | 62,7281 |

Gated cao hơn residual 0,1358 điểm nhưng thấp hơn shuffled 0,0099 điểm.
Không nên quy phần hơn residual cho correlation thật khi shuffled gần ngang
bằng. Đây là một seed và một lượt khảo sát trên validation đã dùng phát triển.

Paired bootstrap 4.000 lần trên các mẫu validation cho khoảng percentile 95%
của chênh Macro-F1 gated − baseline là **[−0,7417; +0,3261] điểm**, và gated −
shuffled là **[−0,5119; +0,5085] điểm**. Cả hai chứa 0. Các khoảng này chỉ mô
tả bất định lấy mẫu có điều kiện trên checkpoint đã fit; không bao gồm biến
thiên seed train hoặc bất định do chọn thiết kế/checkpoint trên validation.
Không xem đây là kiểm định xác nhận cải thiện hay chứng minh tương đương.

**Phép bật/tắt correction cho thấy tác động trực tiếp rất nhỏ.**

Đã restore hai checkpoint gated bằng cơ chế kiểm hash của pipeline, nạp strict
state dict và chạy inference CPU float32 với tokenizer chậm đúng revision.
Để giảm thời gian CPU, các mẫu được sắp theo chiều dài, batch 32 và cắt phần
padding cuối đã bị attention mask che. Không thay token thật hoặc vị trí token.
Mỗi lần encoder forward chỉ tính một lần; từ cùng features tính `z0`, gate,
message và `z = z0 + alpha * gate * message`. Công thức này khớp bitwise với
`model.head(h)` trong từng batch CPU.

Với gated graph thật, toàn bộ 57.848 quyết định nhị phân tái lập đúng Kaggle;
sai số xác suất lớn nhất `2,09e-6`. Khi tắt correction, giữ nguyên toàn bộ
encoder và semantic head đã được train cùng nhánh gated:

| Checkpoint | Macro-F1 tắt correction (%) | Macro-F1 bật correction (%) | Lợi ích trực tiếp (điểm) | Quyết định đổi | Sửa đúng / làm sai thêm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gated + positive | 61,6206 | 61,6907 | +0,0701 | 8 / 57.848 | 5 / 3 |
| Gated + shuffled | 61,6792 | 61,7006 | +0,0214 | 2 / 57.848 | 2 / 0 |

Correction của graph thật chỉ thay đổi khoảng **0,0138%** quyết định nhãn.
Mô hình nền bên trong checkpoint gated, khi tắt nhánh, thấp hơn baseline độc
lập 0,2672 điểm; correction bù lại 0,0701 điểm, còn thiếu 0,1971 điểm.
Phân rã này chỉ mô tả các checkpoint đã train. Không thể dùng ablation lúc
inference để loại trừ tác động gián tiếp của nhánh lên gradient/đường huấn luyện.

Shuffled có **một trường hợp sát ngưỡng** sai khác CPU/GPU: mẫu index 1057,
nhãn disapproval, xác suất Kaggle `0.5000000596` và CPU khoảng `0.49999934`.
Sai số xác suất lớn nhất toàn tập là `2,84e-6`. Macro-F1 CPU bật nhánh vì vậy
là 61,7056%, khác số chính thức 61,7006%. Bảng trên giữ predictions Kaggle
gốc cho phía bật nhánh. Phía tắt nhánh dùng
`sigmoid(logit(p_Kaggle) - delta_CPU)`; toàn bộ quyết định tắt nhánh khớp
`z0` CPU trực tiếp. Giá trị `|z0|` nhỏ nhất là `0,0001138` ở shuffled và
`0,0006627` ở gated thật. Chi tiết hai cách tính và sai khác số học được lưu
riêng trong JSON, không ghi đè output huấn luyện.

**Gate hoạt động; biên độ cạnh học được đang hạn chế correction.**

Công thức là `D = A * tanh(edge_weights)`. Với graph thật:

| Chỉ số | Giá trị |
| --- | ---: |
| Gate trung bình trên validation | 0,32484 |
| Gate min / max | 0,000812 / 0,998901 |
| Edge weights trên cạnh thật, min / max | −0,071009 / +0,064477 |
| Cạnh hiệu dụng dương / âm | 106 / 50 |
| `max_i sum_j abs(D_ij)` | 0,062509 |
| `mean(abs(z − z0))` | 0,002464 |
| `p95(abs(z − z0))` | 0,014842 |
| `max(abs(z − z0))` | 0,059796 |
| Thay đổi xác suất tuyệt đối trung bình | 0,000190 |
| Thay đổi xác suất tuyệt đối lớn nhất | 0,011510 |

Gate không bị kẹt ở mức khởi tạo 0,1 và edge weights không còn 0. Với trọng
số hiện tại, ngay cả gate bằng 1 và alpha bằng 1, trị tuyệt đối correction
cũng bị chặn bởi tổng trị tuyệt đối hàng D, lớn nhất khoảng 0,0625 logit.
Alpha 1 là trần cho phép theo thiết kế, không có nghĩa correction thực tế
cỡ 1 logit.

Một số cạnh hiệu dụng lớn gồm nervousness → fear (+0,04380), sadness → grief
(−0,03994), sadness → embarrassment (−0,03760), sadness → disappointment
(+0,03092). Chiều mũi tên là nguồn → nhãn nhận. Graph positive chỉ quy định
mặt nạ; trọng số học được có thể âm, đúng công thức hiện tại, không phải lỗi
dấu graph. Những cạnh này chưa đủ để chứng minh cải thiện chất lượng.

Nguồn: [gated_diagnostics.json](../../artifacts/analysis/E3_head_20261215_165042_059648/gated_diagnostics.json)
và [gated_shuffled_diagnostics.json](../../artifacts/analysis/E3_head_20261215_165042_059648/gated_shuffled_diagnostics.json).

**F1 từng nhãn tăng giảm không đồng đều.**

Gated tăng ở 12 nhãn, giảm ở 15 và giữ nguyên ở 1 nhãn so với baseline.

| Nhãn | Support validation | Baseline F1 (%) | Gated F1 (%) | Chênh lệch (điểm) |
| --- | ---: | ---: | ---: | ---: |
| desire | 102 | 56,1224 | 59,5122 | +3,3897 |
| nervousness | 109 | 51,1811 | 54,0984 | +2,9173 |
| pride | 87 | 68,0851 | 70,4545 | +2,3694 |
| approval | 119 | 70,1195 | 66,9421 | −3,1774 |
| confusion | 89 | 58,0645 | 55,1402 | −2,9243 |
| disapproval | 123 | 42,1769 | 39,5349 | −2,6420 |

Đây là so sánh hai mô hình train riêng, không phải lợi ích trực tiếp của
correction từng nhãn. Ví dụ desire/nervousness/pride không có quyết định đổi
khi tắt nhánh trên checkpoint gated. Không thể nói các mức tăng đó do cạnh
correlation trực tiếp sửa dự đoán.

Gated so với baseline giảm TP từ 2.736 xuống 2.706, giảm FP từ 2.005 xuống
1.962, tăng FN từ 1.222 lên 1.252. Tức giảm 43 FP nhưng thêm 30 FN. Tổng lỗi
nhị phân giảm 13 nên Hamming loss tốt hơn; phân bố lỗi theo nhãn và mất TP
khiến Macro-/Micro-F1 thấp hơn.

History của cả bốn run có validation loss thấp nhất ở epoch 2, rồi tăng trong
khi train loss giảm; Macro-F1 đạt tốt nhất ở epoch 10–12. Đây là dấu hiệu
overfitting theo weighted BCE, chưa phải lý do đổi checkpoint sang epoch 2:
protocol đã chọn theo Macro-F1 tại threshold 0,5, và việc chọn hiện tại đúng.

Bảng đầy đủ: [per_label_comparison.csv](../../artifacts/analysis/E3_head_20261215_165042_059648/per_label_comparison.csv).

![So sánh checkpoint và F1 từng nhãn](../../artifacts/analysis/E3_head_20261215_165042_059648/head_review.png)

**Bước tiếp theo nên cô lập khả năng học của nhánh correction trước.**

1. Giữ baseline là cấu hình thắng của v2. Kết quả hiện tại phù hợp với một
   ablation chưa cải thiện; chưa đủ kết luận correlation nói chung không hữu ích.
2. Tạo một thực nghiệm mới: lấy cùng baseline đã chọn, đóng băng toàn bộ
   encoder và semantic head, cache features cùng `z0` của **train và
   validation** ở eval mode. Chỉ học gate/edge trên train; validation chỉ dùng
   chọn checkpoint/cấu hình. So sánh baseline không correction, positive
   graph và shuffled graph từ chính cùng mô hình nền. Giữ threshold 0,5,
   graph train-only, loss và ngân sách nhánh giống nhau giữa hai graph.
3. Thử LR riêng cho nhánh, chẳng hạn lưới `1e-4, 1e-3, 3e-3`, thay vì buộc
   nhánh khởi tạo 0 dùng cùng LR `5e-5` với backbone. Đây là giả thuyết cần
   thử, không phải nguyên nhân đã được xác nhận hoặc bảo đảm tăng F1.
   Cache giúp các lượt học nhánh 22.316 tham số có chi phí thấp hơn train lại
   toàn bộ encoder. Theo dõi đồng thời correction magnitude, số quyết định
   đổi và khoảng cách true graph − shuffled.
4. Nếu nhánh thật vượt baseline và shuffled ổn định trong kiểm tra nhỏ, mới
   xác nhận bằng paired seeds và cân nhắc end-to-end với LR encoder/nhánh
   riêng. Nếu vẫn gần shuffled hoặc correction không có lợi, ưu tiên dừng
   công thức gated hiện tại và ghi nhận ablation, trước khi mở rộng ngân sách.

Thực nghiệm đóng băng mô hình nền thay đổi protocol so với v2 train từ
pretrained; cần thư mục/config mới và báo cáo riêng, không ghép kết quả của
nó vào bảng v2 như cùng điều kiện. Không cần tăng epoch hoặc chạy cả bộ nhiều
seed end-to-end trước khi kiểm tra được giả thuyết nhỏ này.

Đã lưu scripts đã chạy trong thư mục phân tích: `analyze_vigo_head.py`,
`align_vigo_ablation.py`, `bootstrap_vigo_head.py` và
`render_vigo_head_review.py`. Mọi sửa đổi lần rà soát này chỉ là tài liệu và
artifact phân tích mới; notebook, model code và output huấn luyện giữ nguyên.
