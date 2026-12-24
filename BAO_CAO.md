# Đánh giá StructQA ngoại tuyến

## Kết luận

Bộ xếp hạng theo cặp tìm đúng đoạn đầu tiên nhiều hơn baseline 214 câu trên 2.653 câu có đáp án của UIT-ViQuAD 2.0. Trên bộ nội bộ, 27/30 câu trả lời có đủ chuỗi dữ kiện yêu cầu, so với 15/30 ở baseline và 20/30 ở bản cải tiến trước khi sửa. Đây là hai phép đo khác nhau. Cần kiểm định độc lập trước khi tuyên bố độ chính xác trên tài liệu bất kỳ.

## 1. Phạm vi và thiết kế

- [Baseline](https://drive.google.com/drive/folders/1MoXt2s0cV7ZqwLXo0fP-9x6ujjL3ccE7) chạy DocumentRAGEngine, chế độ cms_rag. Mã gốc có ở research/baseline.py. Không chạy nhánh SmolLM.
- [Bản cải tiến trước](https://drive.google.com/drive/folders/1E1dcoyUY7lk63KCmyAfeZLdcdihWckFb) chạy webapp/rag_engine.py trong thư mục mới trên CPU, không nạp checkpoint Struct-HOPE hay bộ mã hóa học sẵn. Kết quả này không đại diện cho phiên bản có đầy đủ checkpoint.
- Bản mới có bộ đọc và định tuyến SA-CMS kế thừa. Giao diện mới dùng offline/server.py và offline/memory.py. Trọng số huấn luyện mới là hai bộ xếp hạng thống kê. Không huấn luyện lại mạng Struct-HOPE hay dùng LLM ngoài. Người dùng nhận trích đoạn có nguồn và có thể kiểm tra từng đoạn. Hệ thống không tự sinh lời giải hoặc bảo đảm suy luận nhiều bước.
- Tệp Word và PDF dùng bộ đọc cục bộ. Tiêu đề, mục con, bảng Word, đoạn và số trang PDF được giữ khi nhận diện được. Mỗi mục có đường dẫn cấp cha. Giảm ưu tiên mục lục, tách vế câu hỏi, lấy thêm bằng chứng theo mục và giới hạn độ dài.

## 2. Huấn luyện và đo truy xuất

Dữ liệu [taidng/UIT-ViQuAD2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0) gồm 28.454 câu train và 3.814 câu validation. Không dùng câu validation để cập nhật trọng số. Không phát hiện câu hỏi trùng sau khi bỏ khoảng trắng đầu cuối và chuẩn hóa hoa thường hoặc đoạn nguồn trùng tuyệt đối giữa hai tập trong phép đo. Không kiểm tra toàn bộ diễn đạt tương đương.

1. Bộ phân loại điểm từng đoạn dùng 90 cây gradient boosting, sâu tối đa 4. Lấy ngẫu nhiên 12.000 câu train, seed 43, tạo 48.000 cặp câu hỏi–đoạn, gồm 8.105 cặp dương. Các câu không có đáp án đóng góp cặp âm. Khi dùng riêng, bộ này chỉ đạt 1.566/2.653 ở top 1. Kết quả thăm dò được lưu ở research/pointwise_results.json. Sau lần đo này, thiết kế được thay đổi. Validation vì vậy đã tham gia chọn thiết kế.
2. Bộ theo cặp dùng 8.130 câu có đáp án, chia nhóm tối đa 18 tiêu đề, trộn seed 83. Mỗi câu có 5 đoạn gây nhiễu lấy từ BM25. Hồi quy logistic trên chênh lệch 13 đặc trưng và cặp đảo chiều. Có 40.650 cặp trước khi đảo. Đặc trưng gồm điểm BM25, IDF, từ và cụm từ, dấu tiếng Việt, mức khớp trong câu, tên, số và chiều dài. Hai bộ có thể dùng cùng câu train.
3. Đo trên 557 đoạn duy nhất của validation. Cả hai phía nhận cùng câu hỏi và kho đoạn, không có tiêu đề gợi ý. Baseline dùng retrieve gốc với bộ nhớ đệm cho chuẩn hóa dấu. Mô hình mới xếp lại 30 ứng viên BM25. Đúng khi mã đoạn nguồn xuất hiện trong top k. Không chấm 1.161 câu không có đáp án trong phép đo này. Không đo toàn bộ giao diện, OCR hay khả năng từ chối bằng số liệu bảng dưới.

| Bộ truy xuất | Đúng top 1 | Đúng top 5 |
|---|---:|---:|
| Baseline Drive | 1.800 (67,85%) | 2.332 (87,90%) |
| BM25 mới trước xếp lại | 1.802 (67,92%) | 2.320 (87,45%) |
| BM25 và mô hình theo cặp | 2.014 (75,91%) | 2.416 (91,07%) |

Trong so sánh top 1, 400 câu chuyển từ sai thành đúng, 186 câu từ đúng thành sai. Chênh lệch tính trước làm tròn là +8,07 điểm phần trăm. Có 14/19 nhóm tiêu đề cải thiện. Bootstrap theo tiêu đề, lấy lại 19 cụm có hoàn lại 10.000 lần, seed 43, khoảng phân vị 95% từ +5,33 đến +10,22 điểm phần trăm. Khoảng này mô tả tập validation và không hiệu chỉnh việc lựa chọn thuật toán trên cùng tập. Xem research/predictions.json, research/results.json và python -m research.interval.

## 3. Đo luồng hỏi đáp trên 5 tài liệu nội bộ

Dùng 36 câu trong tests/benchmarks/vi_rag_6bucket_gold.jsonl. Mỗi câu độc lập, cùng tài liệu Markdown, không có lịch sử hội thoại trước đó. Đã tham khảo kết quả bộ này để cải tiến thuật toán, vì vậy coi đây là bộ phát triển và kiểm thử hồi quy. Không dùng kết quả này làm độ chính xác kiểm thử độc lập.

| Tiêu chí | Baseline | Bản cải tiến trước, không checkpoint | Bản mới |
|---|---:|---:|---:|
| Nguồn đầu đúng tài liệu | 30/30 | 30/30 | 30/30 |
| Trung bình tỷ lệ dữ kiện tìm thấy | 75,17% | 84,67% | 95,89% |
| Câu chứa tất cả dữ kiện | 15/30 | 20/30 | 27/30 |
| Từ chối đúng ngoài phạm vi | 0/6 | 6/6 | 6/6 |
| Từ chối nhầm trong phạm vi | 0/30 | 0/30 | 0/30 |
| Độ dài trung bình theo từ tách bằng biểu thức chính quy | 446,6 | 272,1 | 261,0 |

Với mỗi câu, đếm chuỗi required_facts xuất hiện sau chuẩn hóa hoa thường, dấu và dấu câu, rồi chia số dữ kiện yêu cầu. Cách chấm này có thể bỏ sót từ đồng nghĩa, không phân biệt đầy đủ dấu thập phân hay phủ định, và có thể thưởng cho trích đoạn dài. Chưa đánh giá độ chính xác từng mệnh đề hay phần thông tin thừa. Các câu còn thiếu gồm q01 (lý thuyết AI), q10 (dòng tiền tự do) và q27 (kiểm thử hiệu năng). Xem toàn văn 108 câu trả lời ở research/suite_predictions.json.

## 4. Bộ nhớ và thử nghiệm vận hành

SQLite lưu tệp gốc, văn bản trích xuất, khối theo trang và mục, phiên bản đang bật, lịch sử và trạng thái truy xuất. Dùng WAL, synchronous FULL và giao dịch. Tệp trùng tên có nội dung khác tạo phiên bản mới. SHA-256 được tính trên tên và dãy byte gốc. Bộ chỉ mục RAM dựng lại sau khởi động hoặc khi thay đổi danh sách phiên bản đang bật. Thư viện lớn cần RAM tương ứng và có thể chậm ở lần hỏi đầu.

Theo từng phiên, lưu ba tín hiệu cho đoạn, mục, tài liệu. Sau Δ lượt, mỗi tín hiệu được nhân với λ^Δ. Khi truy xuất thành công, cộng thêm 1−λ cho nguồn đầu. λ lần lượt bằng 0,45, 0,80 và 0,94. Khi phát hiện câu hỏi nối tiếp, hệ thống tìm mục gần nhất trong tối đa 4 lượt, bổ sung ngữ cảnh và điểm nhớ. Mã phiên bản tách tín hiệu cũ khỏi tệp đã thay thế. Đây là quy tắc cập nhật bộ nhớ truy xuất. Không có bước cập nhật trọng số mô hình từ hội thoại. Chưa có thí nghiệm tách riêng tác động của từng thang.

Đã chạy 7 kiểm thử trong research/test_offline.py. Các trường hợp bao gồm HTTP, bảng DOCX, OCR PDF và DOCX ảnh tiếng Việt, PDF có trang trống, nạp đồng thời 70 tài liệu, lỗi tệp và khôi phục phiên bản, sao lưu rồi phục hồi sang thư mục khác, hỏi tiếp hai phiên khác nhau sau khi dựng lại bộ nhớ. Xem research/test-results.txt. Đây không phải phép thử cắt điện hoặc hỏng ổ đĩa. Cần lưu bản sao riêng.

Đã đọc thử BAOCAOCHUYENNGANH.docx của dự án và 52/52 trang có văn bản trong 2512.24695v1.pdf. Kiểm tra thủ công các trích đoạn về mục đích đề tài, Java, Spring Boot, SSMS, định nghĩa CMS và quy mô huấn luyện 760M. Một số tiêu đề Word có phân cấp không chính xác. Đọc được trang không đảm bảo công thức và bảng đều đúng. Các thử nghiệm tài liệu thật không tính vào hai bảng trên.

## 5. Kiểm định tiếp theo

Khóa trọng số và tiêu chí trước khi thu tài liệu mới. Chia theo tài liệu, bổ sung câu không có đáp án, câu hỏi nối tiếp, thay đổi phiên bản, bảng và ảnh quét. Chấm mù theo từng mệnh đề, độ đầy đủ, nguồn trích, độ chính xác từ chối, thời gian truy xuất và RAM. Đo riêng khi tắt lần lượt xếp hạng, mở rộng mục và tín hiệu nhớ. Chưa có bằng chứng để quy toàn bộ mức tăng cho bộ nhớ đa thang.
