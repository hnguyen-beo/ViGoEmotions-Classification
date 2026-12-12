# Nguồn và quy tắc xây mô tả nhãn E2

Ngày đối chiếu: 12/12/2026. Phiên bản quy tắc: 1.

Tài liệu này xác định nguồn cho từng nhãn và cách biên tập bộ mô tả dùng trong
E2. Đã chốt [`data/label_descriptions.csv`](../../data/label_descriptions.csv)
phiên bản `descriptions_v1`, đủ 28 nhãn, ngày 12/12/2026. Nguồn, quyết định
biên tập và kiểm tra kỹ thuật của CSV được ghi bên dưới. Việc tạo và xác minh
artifact embedding được quản lý riêng trong tài liệu thiết kế E2.
Xem [thiết kế E2](README.md) để biết cách mã hóa mô tả.

## 1. Danh mục nguồn và thứ tự ưu tiên

**S1 — ViGoEmotions, EACL 2026.**
[PDF chính thức](https://aclanthology.org/2026.eacl-long.129.pdf),
[trang xuất bản](https://aclanthology.org/2026.eacl-long.129/).
Dùng định nghĩa ở Phụ lục C.2 làm nguồn chính; đối chiếu C.2 tiếng Anh và
Phụ lục B.1/B.2 khi cần làm rõ. B.1 và B.2 nằm ở trang PDF 20 và 21, tương ứng
trang in 2824 và 2825. Không đưa các ví dụ bình luận của paper vào mô tả.

SHA256 của PDF được đọc ngày đối chiếu:
`3662cffc3226ae9a271183fc355cb5f9b48369ee01c2268d371f0ec42108601b`.
Đây là hash PDF, khác hash notebook hoặc dữ liệu. Nếu PDF được cập nhật,
đối chiếu lại vị trí trang và ghi thay đổi nguồn.

**S2 — Mapping của pipeline Scenario 1.**
[Mapping dùng với dữ liệu](../../data/processed_paper_s1/label_mapping.json)
và [label_dict nguồn](../paper_s1/label_dict.json). Mapping quyết định ID/tên
nhãn, không tự sắp lại theo alphabet hoặc nhóm cảm xúc trong paper.

| File đối chiếu ngày lập tài liệu | SHA256 |
| --- | --- |
| `data/processed_paper_s1/label_mapping.json` | `37e5583576b4d9c601d3e1099b7eab3b343597e0a4f95b9913e14c5abe053793` |
| `docs/paper_s1/label_dict.json` | `5015c6952d46df7fb1fafebedb9313bfff517e777fe3a80f2324a0f4bf0a371e` |

Nguồn mapping và revision tác giả đã ghi trong
[sources.json của E1](../paper_s1/sources.json). Hai file có cấu trúc khác nhau;
đối chiếu quan hệ tên–ID, không yêu cầu chúng có cùng hash byte.

**S3 — Proposal và mô tả cũ của dự án.**
[Proposal tại commit 316ef16](https://github.com/hnguyen-beo/ViGoEmotions-Classification/blob/316ef16d76e72364bbba2758a41f09c486c85d86/README.md), mục 4.2;
[CSV cũ tại cùng commit](https://github.com/hnguyen-beo/ViGoEmotions-Classification/blob/316ef16d76e72364bbba2758a41f09c486c85d86/data/label_descriptions.csv).
Đây là nguồn lịch sử cho thiết kế và bản nháp để tham khảo; không coi CSV cũ
là định nghĩa chính thức đã được paper xác nhận. Nội dung mới phải đối chiếu S1.

**S4 — Cơ sở phương pháp label semantics.**
[Gaonkar et al., ACL 2020](https://aclanthology.org/2020.acl-main.426.pdf), mục 3.
Nguồn này giải thích hướng khai thác nhãn; không cung cấp định nghĩa chính thức
cho 28 nhãn ViGoEmotions hoặc công thức cosine của proposal nhóm.

Khi các nguồn khác nhau, giữ tên/ID theo S2; bắt đầu từ C.2 của S1, dùng các
phần khác của cùng paper để giải quyết điểm chưa rõ, rồi ghi quyết định biên
tập. Không âm thầm ghép các định nghĩa mâu thuẫn hoặc gọi bản biên tập là trích
nguyên văn.

## 2. Vị trí định nghĩa của đủ 28 nhãn

Tất cả hàng trong bảng dùng nguồn **S1, mục C.2**. Trang PDF đếm từ 1, bao gồm
trang đầu paper; trang in là số ở chân trang. Liên kết trang trỏ tới PDF nguồn.
Bảng là chỉ mục truy nguồn; nội dung thực sự để mã hóa nằm trong CSV v1.

| label_id | label_name | Trang PDF | Trang in |
| ---: | --- | --- | --- |
| 0 | amusement | [22](https://aclanthology.org/2026.eacl-long.129.pdf#page=22) | 2826 |
| 1 | excitement | [22](https://aclanthology.org/2026.eacl-long.129.pdf#page=22) | 2826 |
| 2 | joy | [22](https://aclanthology.org/2026.eacl-long.129.pdf#page=22) | 2826 |
| 3 | love | [22](https://aclanthology.org/2026.eacl-long.129.pdf#page=22) | 2826 |
| 4 | desire | [22](https://aclanthology.org/2026.eacl-long.129.pdf#page=22) | 2826 |
| 5 | optimism | [22–23](https://aclanthology.org/2026.eacl-long.129.pdf#page=22) | 2826–2827 |
| 6 | caring | [23](https://aclanthology.org/2026.eacl-long.129.pdf#page=23) | 2827 |
| 7 | pride | [23](https://aclanthology.org/2026.eacl-long.129.pdf#page=23) | 2827 |
| 8 | admiration | [23](https://aclanthology.org/2026.eacl-long.129.pdf#page=23) | 2827 |
| 9 | gratitude | [23](https://aclanthology.org/2026.eacl-long.129.pdf#page=23) | 2827 |
| 10 | relief | [23–24](https://aclanthology.org/2026.eacl-long.129.pdf#page=23) | 2827–2828 |
| 11 | approval | [24](https://aclanthology.org/2026.eacl-long.129.pdf#page=24) | 2828 |
| 12 | realization | [24](https://aclanthology.org/2026.eacl-long.129.pdf#page=24) | 2828 |
| 13 | surprise | [24](https://aclanthology.org/2026.eacl-long.129.pdf#page=24) | 2828 |
| 14 | curiosity | [24](https://aclanthology.org/2026.eacl-long.129.pdf#page=24) | 2828 |
| 15 | confusion | [24](https://aclanthology.org/2026.eacl-long.129.pdf#page=24) | 2828 |
| 16 | fear | [25](https://aclanthology.org/2026.eacl-long.129.pdf#page=25) | 2829 |
| 17 | nervousness | [25](https://aclanthology.org/2026.eacl-long.129.pdf#page=25) | 2829 |
| 18 | remorse | [25](https://aclanthology.org/2026.eacl-long.129.pdf#page=25) | 2829 |
| 19 | embarrassment | [25](https://aclanthology.org/2026.eacl-long.129.pdf#page=25) | 2829 |
| 20 | disappointment | [26](https://aclanthology.org/2026.eacl-long.129.pdf#page=26) | 2830 |
| 21 | sadness | [26](https://aclanthology.org/2026.eacl-long.129.pdf#page=26) | 2830 |
| 22 | grief | [26](https://aclanthology.org/2026.eacl-long.129.pdf#page=26) | 2830 |
| 23 | disgust | [26](https://aclanthology.org/2026.eacl-long.129.pdf#page=26) | 2830 |
| 24 | anger | [26](https://aclanthology.org/2026.eacl-long.129.pdf#page=26) | 2830 |
| 25 | annoyance | [26](https://aclanthology.org/2026.eacl-long.129.pdf#page=26) | 2830 |
| 26 | disapproval | [26](https://aclanthology.org/2026.eacl-long.129.pdf#page=26) | 2830 |
| 27 | neutral | [26–27](https://aclanthology.org/2026.eacl-long.129.pdf#page=26) | 2830–2831 |

## 3. Các điểm nguồn cần xử lý khi viết CSV

### Love và caring

Phần định nghĩa tiếng Việt C.2 của hai nhãn trùng câu, còn tiếng Anh và B.1
phân biệt được chúng. Khi biên tập, đối chiếu cả hai phần: `love` cần thể hiện
gắn bó/yêu thương; `caring` cần thể hiện chăm sóc/hỗ trợ. Đây là quyết định diễn
đạt lại, phải ghi nguồn C.2 + B.1. Không chép hai câu trùng vào CSV. [Nguồn S1](https://aclanthology.org/2026.eacl-long.129.pdf#page=22).

Với encoder tạo E ở `eval` và cùng pipeline, hai chuỗi giống nhau tạo cùng
embedding. Trong công thức E2, hai nhãn như vậy có cùng phần điểm cosine và chỉ
còn khác bias. Vì thế phải kiểm tra trùng cả trước và sau chuẩn hóa.

### Neutral

Mô tả dùng nghĩa không biểu đạt rõ cảm xúc/thái độ. Quy tắc gán nhãn độc quyền
trong nguồn là hướng dẫn annotation, không chuyển thành ràng buộc hậu xử lý
mới của E2. [Nguồn S1](https://aclanthology.org/2026.eacl-long.129.pdf#page=26).

### Các cặp và nhóm cần đọc cạnh nhau

Khi biên tập, rà soát cùng lúc `amusement/excitement/joy`, `love/caring`,
`pride/admiration`, `approval/disapproval`, `curiosity/confusion/realization`,
`fear/nervousness`, `disappointment/sadness/grief` và `anger/annoyance/disgust`.
Đây là danh sách rà soát nội dung của nhóm, chưa phải kết luận về các cặp hay
nhầm từ predictions. Giữ ý phân biệt có trong nguồn; tránh viết tất cả thành
những câu chung chung chỉ đổi tên cảm xúc.

## 4. Quy tắc biên tập mô tả phiên bản đầu

Các quy tắc sau là quy ước của dự án cho bước tạo CSV:

1. Một nhãn có một câu tiếng Việt ngắn, độc lập, giải thích trạng thái hoặc thái
   độ. Ưu tiên khoảng 15–35 đơn vị ngăn bởi khoảng trắng; không kéo dài câu chỉ
   để đạt khoảng này. Kiểm tra giới hạn tokenizer riêng khi tạo E.
2. Dùng cách diễn đạt nhất quán nhưng giữ nội dung phân biệt từng nhãn. Có thể
   rút gọn định nghĩa; không thêm giả thuyết tâm lý hay giới hạn nghĩa ngoài nguồn.
3. Không thêm ID, tên tiếng Anh, tên nguồn hoặc số trang vào `description_vi`.
   Các phần đó nằm ở cột nhận diện và tài liệu provenance, không phải input model.
4. Không đưa ví dụ bình luận, từ khóa lấy từ lỗi dự đoán, emoji minh họa hoặc
   danh sách cảm xúc đồng xuất hiện vào mô tả lượt đầu.
5. Chỉ dùng tài liệu định nghĩa để soạn phiên bản đầu; không khai thác nội dung
   train/validation/test để viết các câu giống mẫu trong dataset. Không dùng
   test hoặc kết quả test để chọn, sửa hay xếp hạng mô tả.
6. Giữ Unicode tiếng Việt và dấu câu thông thường. Chuẩn hóa Scenario 1 + PyVi
   diễn ra ở bước tạo E, không ghi đè mất mô tả gốc trong CSV.
7. Giữ schema CSV `label_id,label_name,description_vi`; đủ 28 hàng theo ID 0–27.
   Không thêm cột nguồn vào CSV nếu loader chỉ nhận ba cột này.
8. Khi thay nội dung, tăng phiên bản mô tả và tạo artifact E mới; không ghi đè
   E của run đã có. Dùng cùng một phiên bản mô tả/E cho các seed so sánh.

## 5. Rà soát và ghi nhận phiên bản

Bộ mô tả v1 được rà soát theo các tiêu chí sau:

- Đủ 28 hàng và tên/ID đúng S2; không có hàng dư, thiếu hoặc trùng.
- Mỗi câu truy được về hàng trong bảng nguồn; mọi diễn đạt lại có ghi nhận.
- Giải quyết được điểm trùng `love/caring`; các nhóm ở mục 3 đã được đọc cạnh nhau.
- Không có mô tả rỗng/trùng, kể cả sau chuẩn hóa và PyVi.
- Không có ví dụ dataset, thông tin nguồn, tương quan hoặc quy tắc decoder
  lẫn vào input mô tả.
- Đọc lại bản CSV hoàn chỉnh; nếu nhóm có hai thành viên, ghi nhận người soạn
  và người rà soát thực tế, không tự đánh dấu đã được người dùng duyệt.

Các kiểm tra đã thực hiện và quyết định diễn đạt lại nằm ở mục 6–7. Khi sửa
CSV sau phiên bản này, cập nhật ngày/phiên bản, lý do, nguồn bổ sung và hash;
chạy lại kiểm tra trước khi tạo artifact E mới.

## 6. Bản chốt descriptions_v1 và kết quả kiểm tra

| Thuộc tính | Giá trị |
| --- | --- |
| CSV | [data/label_descriptions.csv](../../data/label_descriptions.csv) |
| Phiên bản nội dung | `descriptions_v1` |
| Ngày chốt cho lượt đầu | 12/12/2026 |
| Soạn và rà soát | Codex soạn, tự rà soát theo nguồn và các nhóm ở mục 3 |
| Phạm vi rà soát | Đối chiếu nghĩa và kiểm tra kỹ thuật; chưa có xác nhận rà soát độc lập của thành viên nhóm hoặc đánh giá thực nghiệm |
| Encoding / dòng | UTF-8, Unicode NFC, LF; 1 header + 28 dòng dữ liệu |
| Schema | `label_id,label_name,description_vi` |
| Mapping | Đủ ID 0–27 theo thứ tự; tên/ID khớp cả hai file S2 |
| Độ dài mô tả gốc | 16–22 đơn vị ngăn bởi khoảng trắng; mỗi mô tả một câu |
| Rỗng / trùng | 0, ở cả ba mức: gốc, sau Scenario 1, sau PyVi |
| Độ dài token | 27–40, đã gồm token đặc biệt; 0 mô tả vượt giới hạn 200 |
| Padding | Tất cả input đạt đúng 200 vị trí; mask khớp số token thực, không bị truncation |
| Tokenizer | `XLMRobertaTokenizer`, `use_fast=False`, chỉ đọc cache local |
| Tokenizer revision | `196a62afad9cbe4f52a54aabad828b13f0eec59a` |
| Tiền xử lý kiểm tra | `Scenario1Normalizer` hiện tại, sau đó `pyvi.ViTokenizer.tokenize` một lần |
| Python / thư viện | Python 3.11.17; emoji 2.14.1; PyVi 0.1.1; Transformers 4.52.4; SentencePiece 0.2.0; NumPy 2.0.2; scikit-learn 1.6.1 |
| Dữ liệu đọc để kiểm tra | CSV mô tả, mapping, cấu hình E1, từ điển chuẩn hóa và tokenizer; không đọc nội dung split train/validation/test |

Đã đọc lại từng câu và các chuỗi sau PyVi, không chỉnh quy tắc phân đoạn của
baseline để làm đẹp đầu vào riêng cho E2. `love/caring` khác nhau cả trước và
sau xử lý. Mô tả `neutral` không giới hạn thành câu cung cấp thông tin và không
chèn quy tắc ép nhãn độc quyền vào input model. Những quy tắc biên tập ở mục 4
được kiểm tra bằng đọc nội dung và kiểm tra schema/chuỗi; kiểm tra tự động không
tự chứng minh rằng embedding sẽ phân biệt tốt các cảm xúc.

| Nội dung được hash | SHA256 |
| --- | --- |
| Byte CSV v1 | `464110ecc5880dd17ff9858e5b0148e2e3604a686832260ef2578bb6ae1e8757` |
| Chuỗi sau Scenario 1 theo ID | `26a2090cbb4df0ab268360a684762017b00bd25180fa9017c26bf113b92be50a` |
| Chuỗi model_text sau PyVi theo ID | `c660a7b05ab421c702164692804d297a5c836c65e2b242676d3f9a0d897a9fe6` |

Hai hash chuỗi dùng UTF-8 của 28 chuỗi theo ID, nối bằng LF và thêm một LF
cuối. Chúng ghi nhận đầu vào văn bản, không phải hash embedding. Đổi xuống dòng
hoặc cách quoting CSV có thể đổi hash byte mà chưa đổi nội dung mô tả; mọi thay
đổi vẫn cần được kiểm tra và ghi nhận trước khi dùng lại artifact.

## 7. Nhật ký biên tập đủ 28 nhãn

Toàn bộ mô tả v1 là câu diễn đạt lại ngắn gọn, không phải trích nguyên văn.
Mỗi hàng dùng C.2 tại trang đã dẫn ở mục 2 làm nguồn chính; cột nguồn đối chiếu
ghi rõ những phần bổ sung đã dùng. Không lấy ví dụ bình luận hoặc kết quả dự
đoán làm nội dung. Số token tính sau Scenario 1 + PyVi, gồm token đặc biệt.

| ID | Nhãn | Nguồn đối chiếu | Quyết định biên tập v1 | Token |
| ---: | --- | --- | --- | ---: |
| 0 | amusement | C.2 | Giữ trọng tâm hài hước, giải trí để phân biệt với vui vẻ nói chung. | 30 |
| 1 | excitement | C.2 + B.1 | Giữ phấn khích và yếu tố sự kiện đang diễn ra/được mong chờ. | 34 |
| 2 | joy | C.2 + B.1 | Dùng vui vẻ, hạnh phúc và mãn nguyện; không thêm bối cảnh hài hước. | 29 |
| 3 | love | C.2 tiếng Anh + B.1 | Diễn đạt lại theo gắn bó và yêu thương; xử lý câu tiếng Việt trùng caring. | 37 |
| 4 | desire | C.2 | Giữ mong muốn mạnh mẽ, không giới hạn vào một loại đối tượng. | 27 |
| 5 | optimism | C.2 | Rút gọn phần hy vọng và kết quả tích cực dù còn khó khăn. | 36 |
| 6 | caring | C.2 + B.1 | Dùng quan tâm, chăm sóc và hỗ trợ để tách khỏi sự gắn bó ở love. | 34 |
| 7 | pride | C.2 | Rút gọn tự hào về phẩm chất, thành quả, đóng góp cá nhân hoặc tập thể. | 40 |
| 8 | admiration | C.2 + B.1 | Giữ kính trọng người khác; B.1 hỗ trợ cách diễn đạt về thành tựu. | 33 |
| 9 | gratitude | C.2 | Giữ phạm vi biết ơn cả người khác và trải nghiệm tích cực. | 28 |
| 10 | relief | C.2 | Giữ việc giảm lo và yên tâm cho bản thân hoặc người khác. | 33 |
| 11 | approval | C.2 | Tập trung thái độ tán thành/ủng hộ, không đồng nhất với vui vẻ. | 37 |
| 12 | realization | C.2 | Giữ sự hiểu ra hoặc nhận ra điều trước đó chưa rõ. | 29 |
| 13 | surprise | C.2 | Giữ yếu tố ngoài dự đoán; không tự gán sắc thái tích cực hoặc tiêu cực. | 34 |
| 14 | curiosity | C.2 | Tập trung mong muốn biết thêm và tìm lời giải đáp. | 33 |
| 15 | confusion | C.2 | Tập trung chưa chắc chắn do thiếu hoặc mâu thuẫn thông tin. | 35 |
| 16 | fear | C.2 | Dùng nguy hiểm và đe dọa, không gộp thành lo âu nói chung. | 34 |
| 17 | nervousness | C.2 | Dùng bất an trước tình huống/kết quả chưa chắc chắn, không bắt buộc có nguy hiểm. | 39 |
| 18 | remorse | C.2 | Giữ tự trách hoặc hối hận khi nhìn lại hành động, quyết định hay lời nói. | 40 |
| 19 | embarrassment | C.2 | Giữ cả xấu hổ của bản thân và xấu hổ thay người khác. | 31 |
| 20 | disappointment | C.2 | Gắn hụt hẫng với kỳ vọng không được đáp ứng. | 31 |
| 21 | sadness | C.2 | Giữ buồn/đau lòng nói chung, không bắt buộc có mất mát hoặc kỳ vọng. | 27 |
| 22 | grief | C.2 | Giữ nỗi đau sâu sắc gắn với mất mát; không chỉ giới hạn mất người thân. | 30 |
| 23 | disgust | C.2 | Giữ ghê tởm, phản cảm và khinh bỉ; tránh đồng nhất với phiền toái. | 36 |
| 24 | anger | C.2 + B.1 | Giữ tức giận, bức xúc trước sai trái, bất công hoặc điều không vừa ý. | 35 |
| 25 | annoyance | C.2 | Dùng bực mình, phiền toái; không thêm điều kiện phải có sai trái/bất công. | 37 |
| 26 | disapproval | C.2 | Tập trung thái độ không tán thành một ý kiến, hành động hay tình huống. | 39 |
| 27 | neutral | C.2 | Dùng nghĩa không biểu lộ cảm xúc/thái độ; bỏ các chỉ dẫn annotation khỏi mô tả. | 34 |

Bản v1 này được chốt làm đầu vào cho bước tạo E. Việc hoàn tất CSV không hàm ý
E2 đã được triển khai, được thành viên nhóm duyệt độc lập hoặc đạt kết quả tốt
hơn E1; các kiểm tra gradient/checkpoint và chất lượng thực nghiệm thuộc bước sau.
