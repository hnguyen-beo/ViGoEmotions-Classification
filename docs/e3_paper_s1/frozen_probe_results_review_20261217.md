**Đánh giá output notebook frozen correction probe — 17/12/2026**

Bổ sung sau khi tải artifact: xem
[kiểm tra checkpoint, cache và lỗi từng mẫu](frozen_probe_artifact_review_20261217.md).
Nội dung dưới đây ghi lần rà soát output notebook trước khi có artifact.

Đã đọc toàn bộ cell và output trong
[03d_frozen_correction_probe.ipynb](../../notebooks/03d_frozen_correction_probe.ipynb),
đối chiếu embedded runner với script local và kiểm tra log 72 epoch.
Kết luận: lượt chạy đúng thiết kế; correction trên E2 cố định có cải thiện
validation nhỏ, nhưng graph thật chưa cho thấy lợi ích riêng so với graph xáo.
Chưa có cơ sở để ưu tiên mở rộng train end-to-end dựa trên kết quả này.

Phạm vi kiểm tra là **output đã lưu trong notebook và mã thực thi**. Workspace
chưa có bộ artifact probe này, nên chưa kiểm độc lập hash cache/checkpoint,
tính lại metrics từ predictions hoặc phân tích lỗi từng nhãn/mẫu. Các kiểm
tra hash trong quá trình chạy được xác nhận qua runner không thay đổi và
cell prepare/train thành công; không thay thế một lần audit artifact độc lập.

**Notebook hoàn tất đúng cấu hình đã dự định.**

- Sáu code cell có execution count 1–6; không có output error. Papermill ghi
  `exception=null`, thời gian khoảng **5 phút 58 giây**.
- Embedded runner khớp nội dung script local, SHA256
  `109577dc5bdd30dc50dc03c17b47fb27d6b90cd24bebf587e180532c981f4c07`.
- Source commit được ghim đúng `f5eb15aa00f8009bd1b3acc96409e4021cf7fc34`;
  môi trường subprocess là Python 3.11.18, PyTorch 2.6.0 theo uv.lock.
- `LRS=(1e-4,1e-3,3e-3)`, `SEEDS=(42,)`, `EPOCHS=12`. Đủ hai graph × ba LR,
  mỗi run có đủ epoch 1–12: tổng 72 epoch nhánh, không train lại encoder.
- Baseline được mount từ dataset của `thuynga832411`; checkpoint SHA256 vẫn
  là baseline dự kiến:
  `a00acb37ebed7a75bb2c4e7d82708ee5ca134b747c28a6351dad63bffcff4076`.
  Đổi owner/đường dẫn dataset không thay đổi phép so sánh nếu nội dung khớp.
- Cell prepare ghi đã đóng băng **98.745.629 tham số**, dùng `baseline.eval()`
  để tắt dropout, cache đủ **16.531 train / 2.066 validation**, H=768, L=28.
- Baseline cache tái lập Macro-F1 **0,6188777759382444**, Micro-F1
  **0,6290378204391309**, với **0 quyết định khác** predictions gốc. Sai số
  xác suất lớn nhất `1,1920928955078125e-7`.
- Mã khởi tạo correction bằng 0, kiểm equality với logits nền; optimizer chỉ
  nhận tham số correction. Các graph dùng chung cache và paired minibatch
  order tại cùng seed. Không có bước đánh giá test.

Cảnh báo pooler mới khởi tạo xuất hiện khi tải ViSoBERT pretrained, trước
khi nạp checkpoint baseline strict. Việc tái lập toàn bộ dự đoán baseline
cho thấy cảnh báo đó không gây sai lệch baseline trong lượt chạy này.
Metadata Kaggle ghi `isGpuEnabled=false`, nhưng lệnh cache CUDA đã chạy thành
công qua kiểm tra CUDA của runner; không diễn giải metadata đó là cache CPU.

**Kết quả tốt nhất mỗi run cho thấy mức tăng nhỏ.**

Mốc baseline là **61,8878% Macro-F1**. F1 dưới đây lấy từ log in tám chữ số
thập phân, chuyển sang phần trăm; chênh lệch là điểm phần trăm. Sai số do làm
tròn log không ảnh hưởng kết luận ở độ chính xác hiển thị này.

| Graph | LR | Best epoch | Macro-F1 (%) | Δ với baseline (điểm) | Quyết định đổi | Sửa đúng / làm sai thêm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| positive | 1e-4 | 2 | 61,9698 | +0,0820 | 20 | 16 / 4 |
| positive | 1e-3 | 1 | **62,0008** | **+0,1131** | 69 | 47 / 22 |
| positive | 3e-3 | 1 | 61,8495 | −0,0383 | 124 | 82 / 42 |
| shuffled_positive | 1e-4 | 9 | 61,9340 | +0,0462 | 28 | 20 / 8 |
| shuffled_positive | 1e-3 | 2 | 61,9954 | +0,1077 | 62 | 46 / 16 |
| shuffled_positive | 3e-3 | 2 | **62,0116** | **+0,1239** | 99 | 72 / 27 |

Best epoch từ log khớp cả sáu dòng bảng kết quả. Diagnostics trong bảng được
đo ở checkpoint tốt nhất, không phải mặc định ở epoch 12.

Đối chiếu cùng LR:

| LR | Positive − shuffled (điểm phần trăm) |
| --- | ---: |
| 1e-4 | +0,0358 |
| 1e-3 | +0,0054 |
| 3e-3 | −0,1622 |

Ở LR được chọn 1e-3, graph thật chỉ hơn đối chứng **0,0053965 điểm**. Khi cho
cả hai graph cùng cơ hội chọn LR trong cùng lưới, graph thật tốt nhất còn
thấp hơn graph xáo tốt nhất **0,0107928 điểm**, theo giá trị đầy đủ in trong
selection JSON. Không thể kết luận graph xáo tốt hơn ổn định từ chênh nhỏ và
một branch seed; đồng thời kết quả không hỗ trợ quy mức tăng cho Pearson thật.

**`selected="positive"` là đúng thuật toán, không phải chứng minh thắng đối chứng.**

Selection chỉ so baseline với ba LR positive; shuffled là đối chứng không
được chọn làm cấu hình cuối. Vì positive LR 1e-3 vượt baseline nên notebook
ghi `selected="positive"`. Hai trường quan trọng in ngay trong JSON là:

```text
positive_minus_matched_lr_shuffled = +0.0000539649579294
positive_minus_best_shuffled      = -0.0001079278098343
```

Đây là đơn vị tỷ lệ F1, tương ứng +0,0054 và −0,0108 điểm phần trăm.
Candidate positive được chọn không đồng nghĩa graph thật đã chứng minh được
lợi ích hơn graph xáo. `macro_f1_std=NaN` đúng với chỉ một branch seed, không
phải bằng chứng dao động bằng 0.

**LR lớn làm nhánh tác động mạnh hơn, nhưng tăng tác động không bảo đảm tăng F1.**

Ngay tại epoch 1, giữ nguyên base, seed và thứ tự minibatch, mean absolute
correction của positive tăng theo LR:

| LR | Mean abs correction ở epoch 1 | Quyết định đổi ở epoch 1 |
| --- | ---: | ---: |
| 1e-4 | 0,001262 | 4 |
| 1e-3 | 0,020436 | 69 |
| 3e-3 | 0,044058 | 124 |

Như vậy nhánh có thể học và tạo hiệu chỉnh mạnh hơn với LR lớn trong protocol
đóng băng E2. Tuy nhiên, positive LR 3e-3 không vượt baseline ở bất kỳ epoch
nào. Với LR 1e-3, Macro-F1 tốt nhất ở epoch 1 là **62,0008%**, sau đó về
**61,6456% ở epoch 12**, trong khi mean abs correction tăng từ 0,020436 lên
0,076649 và số quyết định đổi tăng từ 69 lên 211.

Đây là diễn biến phù hợp với correction trở nên quá mạnh hoặc kém tổng quát
theo Macro-F1 validation. Output notebook không in train/validation loss mỗi
epoch, nên chưa xác định nguyên nhân tối ưu/overfit từ loss. Có thể kiểm tra
thêm history đầy đủ sau khi có artifact. Việc lưu checkpoint epoch 1 trong
run này là đúng; không nên dùng trọng số epoch 12 chỉ vì train lâu hơn.

Mức tăng LR trong probe xác nhận khả năng tăng tác động của nhánh, nhưng
không đủ kết luận LR là nguyên nhân duy nhất khiến E3 v2 yếu: probe đồng thời
thay đổi việc khởi tạo từ baseline đã fine-tune, đóng băng mô hình nền và cache
ở eval mode. Kết quả probe phải báo cáo riêng với E3 v2 end-to-end.

**Tổng số quyết định sửa đúng cần được đọc cùng F1 từng nhãn.**

Ở positive LR 1e-3, nhánh đổi 69/57.848 quyết định, sửa đúng 47 và làm sai
thêm 22: giảm ròng 25 lỗi nhị phân. Với shuffled LR 3e-3, giảm ròng 45 lỗi.
Positive LR 3e-3 giảm ròng 40 lỗi nhưng Macro-F1 lại thấp hơn baseline.
Điều này hợp lệ: Macro-F1 tính F1 riêng cho từng nhãn rồi trung bình; phân
bố FP/FN giữa các nhãn quan trọng, không chỉ tổng số quyết định đúng.

Chưa có predictions/per-label metrics probe ở local nên chưa thể chỉ ra
nhãn cụ thể nào được lợi hoặc bị hại trong các lượt này. Không nên suy các
nhãn tăng/giảm ở E3 v2 trước đó thành kết quả của probe mới.

**Cách dùng kết quả để quyết định bước tiếp theo.**

1. Giữ kết luận hiện tại ở mức: trên một E2 cố định, nhánh correction có thể
   tăng validation Macro-F1 nhỏ ở checkpoint được chọn, nhưng chưa thấy ưu
   thế của cấu trúc correlation thật so với shuffled.
2. Ưu tiên phân tích lỗi validation của ba mô hình: baseline, positive LR
   1e-3 epoch 1, và shuffled LR 3e-3 epoch 2. So thêm shuffled LR 1e-3 epoch 2
   làm đối chứng cùng LR. Cần predictions/per-label metrics/history để biết
   liệu gain tập trung vào nhãn nào, có giống hiệu chỉnh FP/FN chung không.
3. Chưa ưu tiên tăng epoch/LR hoặc chạy end-to-end nhiều seed với công thức
   này. Nếu cần một vòng xác nhận chi phí thấp, giữ nguyên lưới đã khai báo
   và chạy branch seeds 42/43/44, rồi so mean/std và paired true−shuffled;
   không mở tiếp lưới chỉ để tìm một kết quả thắng. Các seed đó chỉ thay thứ
   tự minibatch trên cùng encoder baseline 42.
4. Nếu không xuất hiện ưu thế ổn định của graph thật, có thể chốt thiết kế
   hiện tại như ablation chưa cho lợi ích riêng của correlation. Sau khi
   chốt các cấu hình báo cáo mới đánh giá test; không dùng lỗi test để chọn
   lại LR, graph hoặc checkpoint.

Một seed và các checkpoint/LR đã chọn trên validation chưa cho phép khẳng
định tăng chất lượng tổng quát hay ý nghĩa thống kê. Không cần graph thật
thắng để thực nghiệm này hữu ích: nó đã giúp phân biệt khả năng học correction
với bằng chứng về chất lượng cấu trúc graph.

![Diễn biến validation Macro-F1 theo epoch](../../artifacts/analysis/E3_frozen_probe_20261217_120524_540427/frozen_probe_learning_curves.png)

Số liệu trích xuất và đường cong được lưu tại
[notebook_review.json](../../artifacts/analysis/E3_frozen_probe_20261217_120524_540427/notebook_review.json),
[best_results.csv](../../artifacts/analysis/E3_frozen_probe_20261217_120524_540427/best_results.csv)
và [biểu đồ PDF](../../artifacts/analysis/E3_frozen_probe_20261217_120524_540427/frozen_probe_learning_curves.pdf).
Notebook người dùng và mã huấn luyện không bị sửa trong lần rà soát này.
