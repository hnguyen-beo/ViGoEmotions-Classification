**Kiểm tra artifact frozen correction probe — 17/12/2026**

Đã audit trực tiếp
[probe_20261217_120524_540427](../../artifacts/experiments/E3_frozen_correction_probe/probe_20261217_120524_540427/),
khôi phục cả sáu checkpoint nhánh, đối chiếu cache với baseline gốc và phân
tích predictions validation. Kết quả hợp lệ, metrics khớp notebook. Bằng
chứng mới cho thấy lợi ích chủ yếu đến từ giảm dự đoán thừa; cấu trúc Pearson
thật chưa thể hiện ưu thế riêng so với graph xáo.

Phân tích này không huấn luyện thêm hoặc đánh giá test. Script tái lập,
số liệu đầy đủ, danh sách mọi quyết định thay đổi và biểu đồ nằm tại
[thư mục audit](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/).

**Các kiểm tra trực tiếp đều qua.**

- Hash tám file shared/cache khớp manifest; runner local khớp hash đã dùng
  chạy Kaggle. Hash train, validation và mapping local cũng khớp.
- Export manifest baseline khớp bản gốc stage graph. Checkpoint nền có SHA256
  `a00acb37ebed7a75bb2c4e7d82708ee5ca134b747c28a6351dad63bffcff4076`.
- Cả train cache 16.531 mẫu và validation cache 2.066 mẫu có ID/thứ tự, nhãn
  đúng dữ liệu nguồn; tensor hữu hạn, không có gradient, shape đúng.
- Dựng lại hai graph từ Pearson lưu sẵn cho đúng tensor và metadata; cả hai
  có 156 cạnh, không self-loop, hàng neutral bằng 0. Graph xáo giữ bậc hàng
  và tập trọng số mỗi hàng. Nó không bảo toàn bậc cột, đúng thiết kế đối chứng.
- Nạp baseline gốc và tính semantic head trên **toàn bộ features đã cache**:
  không có quyết định nào khác logits cache. Sai số xác suất lớn nhất khoảng
  `2,68e-7` trên train và `2,38e-7` trên validation.
- Chạy lại encoder/tokenizer từ văn bản gốc cho 12 mẫu train và 12 mẫu
  validation chọn bằng RNG seed cố định: sai số features lớn nhất `2,08e-6`,
  xác suất lớn nhất `1,02e-6`. Đây là kiểm tra mẫu encoder, không phải chạy
  lại encoder trên toàn bộ corpus.
- Cả sáu checkpoint nhánh nạp strict, graph/checkpoint/cache references khớp.
  Mọi quyết định nhị phân tái lập đúng predictions đã lưu; sai số xác suất
  lớn nhất `1,19e-7`. Metrics tính lại khớp JSON/CSV, sai số dưới `1e-12`.
- Best epoch khớp history; diagnostics tính lại khớp. Edge weights ngoài mặt
  nạ bằng 0; neutral giữ nguyên dự đoán ở cả sáu run.

Chi tiết:
[audit_summary.json](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/audit_summary.json),
[base_reproduction.json](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/base_reproduction.json)
và [runs_diagnostics.json](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/runs_diagnostics.json).

**Các checkpoint chính giữ nguyên kết luận từ notebook.**

F1 biểu diễn theo phần trăm; chênh lệch tính bằng điểm phần trăm.

| Mô hình | Epoch | Macro-F1 (%) | Δ với E2 | Micro-F1 (%) | Weighted-F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen E2 baseline | 10 của lượt train E2 | 61,8878 | — | 62,9038 | 62,9975 |
| Positive LR 1e-3 | 1 của probe | 62,0008 | +0,1131 | 62,9570 | 63,0262 |
| Shuffled LR 1e-3, cùng LR | 2 của probe | 61,9954 | +0,1077 | 62,9848 | 63,0697 |
| Shuffled LR 3e-3, tốt nhất lưới | 2 của probe | 62,0116 | +0,1239 | 63,0000 | 63,0797 |

Positive hơn shuffled cùng LR 0,0054 điểm nhưng thấp hơn shuffled tốt nhất
0,0108 điểm. Đây vẫn là một branch seed trên một baseline cố định; không
diễn giải các chênh nhỏ đó thành thứ hạng ổn định của hai loại graph.

**Lợi ích phần lớn là loại false positive, đi kèm mất một số true positive.**

Các loại thay đổi so với chính baseline cache:

| Loại quyết định | Positive 1e-3 | Shuffled 1e-3 | Shuffled 3e-3 |
| --- | ---: | ---: | ---: |
| False positive được bỏ đúng | 44 | 46 | 72 |
| False negative được khôi phục | 3 | 0 | 0 |
| True positive bị bỏ sai | 18 | 16 | 27 |
| True negative bị đổi thành false positive | 4 | 0 | 0 |
| Tổng quyết định đổi | 69 | 62 | 99 |
| Tổng mẫu có quyết định đổi | 67 | 61 | 97 |

Với positive, FP giảm từ **2.005 xuống 1.965**, TP giảm từ **2.736 xuống
2.721**: giảm ròng 25 lỗi nhị phân. Macro-precision tăng từ 57,8349% lên
58,3285%; Macro-recall giảm từ 67,0735% xuống 66,6581%. Ba FN được khôi phục
thuộc optimism, caring và sadness, mỗi nhãn một trường hợp.

Shuffled LR 3e-3 bỏ đúng 72 FP nhưng mất 27 TP. Toàn bộ thay đổi của nó là
bỏ dự đoán dương, không có trường hợp khôi phục FN. Điều này giúp giải thích
vì sao F1 có thể tăng dù graph xáo không chứa đúng quan hệ nhãn ban đầu.

**Trọng số học được cho thấy xu hướng ức chế dự đoán.**

Ở positive LR 1e-3, 102/156 cạnh hiệu dụng âm, 54 dương; correction logit
trung bình là **−0,01663**. Các cạnh lớn gồm:

| Nguồn → nhãn nhận | Trọng số hiệu dụng D |
| --- | ---: |
| annoyance → disapproval | −0,19328 |
| sadness → grief | −0,17185 |
| sadness → remorse | −0,16638 |
| sadness → embarrassment | −0,15500 |
| sadness → disappointment | +0,14674 |
| nervousness → fear | +0,14088 |

Ở hai checkpoint shuffled LR 1e-3 và 3e-3, **cả 156 cạnh hiệu dụng đều âm**.
Vì p0 và gate không âm, correction của các checkpoint đó chỉ giảm hoặc giữ
nguyên logits. Shuffled tốt nhất có correction trung bình −0,08754, gate
trung bình 0,89965; khoảng 87,06% gate lớn hơn 0,99.

Điều này đúng với công thức `D=A*tanh(edge_weights)`: graph positive chỉ quy
định mặt nạ, dấu hiệu chỉnh do trọng số học được quyết định. Không nên diễn
giải mọi cạnh trong mô hình như một quan hệ đồng xuất hiện làm tăng xác suất.
Các trọng số ở đây mô tả correction có điều kiện trên E2 đã fit.

**F1 từng nhãn cho biết phần tăng và phần đánh đổi.**

Positive LR 1e-3 tăng F1 ở **12 nhãn**, giảm ở **10 nhãn**, giữ nguyên ở 6.
Neutral không nhận cạnh nên giữ nguyên, đúng thiết kế. Các thay đổi nổi bật:

| Nhãn | Support val | E2 F1 (%) | Positive F1 (%) | Δ F1 (điểm) | Thay đổi quyết định |
| --- | ---: | ---: | ---: | ---: | --- |
| relief | 58 | 56,9231 | 59,2000 | +2,2769 | Bỏ đúng 5 FP |
| excitement | 91 | 46,8085 | 48,0874 | +1,2789 | Bỏ đúng 5 FP |
| remorse | 96 | 75,3769 | 76,1421 | +0,7652 | Bỏ đúng 2 FP |
| disgust | 164 | 55,4286 | 53,9589 | −1,4696 | Bỏ đúng 4 FP, mất 5 TP |
| anger | 185 | 61,9266 | 60,7477 | −1,1789 | Bỏ đúng 3 FP, mất 5 TP |
| approval | 119 | 70,1195 | 69,6000 | −0,5195 | Mất 1 TP |

Những mức tăng này chỉ dựa trên vài quyết định. Ví dụ relief tăng 2,28 điểm
F1 từ việc bỏ đúng năm FP trên support validation 58; cần thận trọng khi suy
ra tính ổn định trên dữ liệu khác.

**Một số mẫu validation minh họa cơ chế correction.**

Các giá trị dưới đây là score sigmoid, threshold 0,5; đúng/sai xét theo nhãn
chuẩn trong dataset, không phải đánh giá lại annotation bằng cảm nhận người đọc.

| ID | Văn bản gốc | Nhãn / chuẩn | E2 → positive | Kết quả |
| --- | --- | --- | --- | --- |
| 3121 | phim cực hay và cực cảm động lòng người | excitement / 0 | 0,5290 → 0,4859 | Bỏ FP đúng; đóng góp âm lớn từ joy |
| tik012630 | xin đừng suy nghĩ và xin đừng lo lắng vì đã có tôi ở đây rồi😇 | optimism / 1 | 0,4992 → 0,5012 | Khôi phục FN; đóng góp dương chủ yếu từ caring |
| 14789 | bắt tao chủ thầu vô tù luôn đi ác vừa | disgust / 1 | 0,5082 → 0,4774 | Mất TP; anger có score cao truyền correction âm |
| 29301 | xe hay ní vi sần không sợ mất người yêu hả ta | confusion / 0 | 0,4942 → 0,5113 | Tạo FP; đóng góp dương chủ yếu từ curiosity |

Ví dụ ID 14789 cho thấy một đánh đổi cụ thể: nhãn anger mạnh có thể ức chế
disgust đủ để làm mất một đồng xuất hiện đúng. Danh sách đầy đủ từng quyết
định đổi cùng ba nguồn đóng góp lớn nhất được lưu tại
[positive_lr_0.001_seed_42_changed_predictions.csv](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/positive_lr_0.001_seed_42_changed_predictions.csv).
File chứa attribution trực tiếp theo công thức message, không phải chứng minh
quan hệ nhân quả giữa cảm xúc.

**History xác nhận độ khớp train tăng trong khi validation xấu đi về loss.**

Với positive LR 1e-3:

| Chỉ số | Epoch 1, checkpoint chọn | Epoch 12 |
| --- | ---: | ---: |
| Train loss trong history | 0,084756 | 0,077322 |
| Validation loss | 0,962824 | 0,996161 |
| Validation Macro-F1 (%) | 62,0008 | 61,6456 |
| Mean abs correction | 0,020436 | 0,076649 |
| Quyết định đổi | 69 | 211 |
| Macro-recall (%) | 66,6581 | 65,1011 |

Đây là bằng chứng phù hợp với overfit vào lỗi/phân bố train và correction
ngày càng ức chế recall. Weighted BCE và F1 là hai tiêu chí khác nhau nên
validation F1 có thể tăng nhẹ dù loss tăng; chọn checkpoint bằng F1 là đúng
protocol đã chốt. Không có lý do từ kết quả này để tăng thêm epoch.

Baseline cố định được đánh giá ở eval mode đạt **95,2980% Macro-F1 trên
train**, nhưng **61,8878% trên validation**. Nhánh đang học trên logits train
của một E2 đã fit chính train đó. Đây là một lý do cần kiểm tra nếu tiếp tục
phát triển: lỗi/sự tự tin của base ở train rất khác validation. Dữ liệu hiện
tại chưa chứng minh đây là nguyên nhân duy nhất; không coi việc dùng train
để học nhánh là lỗi rò rỉ validation/test.

**Các khoảng bootstrap chưa hỗ trợ khẳng định tăng ổn định.**

Resample 5.000 lần các mẫu validation, giữ cả 28 nhãn của mỗi mẫu và dùng cùng
resample cho hai mô hình. Khoảng percentile 95% tính bằng điểm phần trăm:

| So sánh | Δ quan sát | Khoảng 95% |
| --- | ---: | ---: |
| Positive 1e-3 − baseline | +0,1131 | [−0,0865; +0,3141] |
| Positive 1e-3 − shuffled 1e-3 | +0,0054 | [−0,2061; +0,2150] |
| Positive 1e-3 − shuffled 3e-3 | −0,0108 | [−0,2267; +0,2192] |

Cả ba chứa 0. Đây là phân tích exploratory có điều kiện trên checkpoint đã
fit và chọn; chưa bao gồm bất định seed train, chọn LR/epoch hoặc việc dùng
validation nhiều lần. Không xem các khoảng này là kiểm định xác nhận hay
chứng minh các mô hình tương đương.

**Một chẩn đoán bổ sung gợi ý nên có đối chứng đơn giản nếu tiếp tục.**

Đã tính mean correction của positive tốt nhất **chỉ trên train**, rồi thay
correction theo câu ở validation bằng vector offset trung bình đó. Macro-F1
đạt **61,9754%**, gần mức 62,0008% của nhánh đầy đủ. Với gate thay bằng mean
gate train theo nhãn, điểm là 61,9699%.

Đây là phép thay thế lúc inference trên nhánh đã fit, không phải mô hình
bias-only/ungated được huấn luyện độc lập, và không được dùng chọn cấu hình
mới. Nó gợi ý kiểm tra một đối chứng chỉ học bias nếu tiếp tục phát triển,
trước khi quy gain cho message passing theo graph. Không kết luận toàn bộ
gain là bias hoặc instance-dependent gate không có giá trị từ phép thử này.

**Hướng tiếp theo từ bằng chứng hiện có.**

Nên chốt probe này là một ablation chẩn đoán: correction có tăng validation
nhỏ, chủ yếu do giảm FP, nhưng chưa có lợi ích riêng được xác nhận của graph
Pearson thật. Chưa ưu tiên mở rộng end-to-end hoặc tiếp tục tăng LR/epoch.

Nếu mục tiêu là hoàn thiện báo cáo, có thể khóa danh sách checkpoint E1/E2/E3
sẽ báo cáo rồi đánh giá test và phân tích lỗi sau khi chốt. Probe đóng băng
E2 cần được ghi thành protocol riêng; không gộp nó vào E3 v2 như cùng điều kiện.
Không dùng kết quả/lỗi test để tiếp tục chọn LR hoặc graph.

Nếu vẫn muốn cải thiện phương pháp, bước nhỏ có cơ sở hơn là một đối chứng
chỉ học bias theo nhãn, giữ cùng E2 cố định và threshold 0,5, hoặc kiểm tra
cách lấy logits train để học correction. Một vòng branch seeds bổ sung có
thể đo biến thiên thứ tự minibatch, nhưng không thay thế baseline độc lập
theo seed encoder và không nên mở thêm lưới chỉ để tìm một điểm thắng.

![F1 từng nhãn và bootstrap](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/artifact_review.png)

Tài liệu xuất kèm:

- [per_label_all_runs.csv](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/per_label_all_runs.csv): đủ 28 nhãn của sáu run.
- [changed_predictions_all_runs.csv](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/changed_predictions_all_runs.csv): toàn bộ quyết định đổi, văn bản và nguồn đóng góp.
- [paired_bootstrap.json](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/paired_bootstrap.json): khoảng bootstrap và giới hạn diễn giải.
- [audit_probe.py](../../artifacts/analysis/E3_frozen_probe_artifact_20261217_120524_540427/audit_probe.py): script tái lập audit.

Notebook, mã huấn luyện và artifact đầu vào không bị sửa trong lần kiểm tra này.
