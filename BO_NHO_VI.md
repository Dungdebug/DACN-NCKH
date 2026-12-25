# SA-CMS và dữ liệu QA tiếng Việt

Xem BAT_DAU.md để cài đặt và chạy web. Gói đã chứa JSONL và trọng số trong webapp/memory_weights.json. Không cần tải lại. Chọn hybrid_sa_cms nếu muốn truy xuất bằng chứng và trích dẫn. Chế độ pure_sa_cms chỉ dùng bộ nhớ củng cố và không có danh sách trích dẫn đoạn thô.

## Thay đổi
- Giới hạn mặc định 64 tài liệu áp dụng cho vector L2. Giữ tóm tắt, quan hệ mục, thẻ dữ kiện và bộ nhớ tài liệu trong RAM. Dựng lại vector từ đường dẫn và tóm tắt khi cần. Số tài liệu lớn vẫn làm tăng RAM và thời gian quét trong chế độ thuần.
- Gộp tối đa ba đoạn khác mã theo điểm giảm dần. Truyền điểm tới tối đa sáu cấp tổ tiên có nút, kiểm tra mã tài liệu và chống vòng lặp. Xóa lịch sử chênh lệch khi xóa tài liệu. Giữ khi lập chỉ mục lại cùng phiên bản. Cơ chế này là cập nhật chỉ mục, không huấn luyện online.
- Trong chế độ thuần, xếp lại tối đa 32 ứng viên đã đủ điều kiện. Kết hợp 85% điểm cũ và 15% điểm liên quan từ hồi quy logistic. Có thể tắt bằng biến môi trường CMS_LOCAL_RANKER=0 trước khi chạy web.

## Nguồn
- Nguyen Lab, ViMQA, https://huggingface.co/datasets/nguyenlab/vimqa . Bản default, train và validation. ViMQA và dữ liệu biến đổi từ nguồn này áp dụng CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/ . Ghi công, dùng phi thương mại và chia sẻ tương tự.
- UIT-ViQuAD 2.0, https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0 . Kiểm tra điều khoản nguồn trước khi phân phối lại.
- Đã chuẩn hóa NFC, lọc câu hỏi trùng validation và benchmark theo bộ lọc dự án, chuyển thành JSONL, tạo cặp dương và âm. Không khẳng định cách ly mọi đoạn văn giữa các tập. Không dùng test. Không ghép các tệp xuất lại vì có nhiều biểu diễn của cùng dữ liệu. Số dòng ở data/external_vi_qa/manifest.json.

## Chạy bằng môi trường Python đã cài requirements_local.txt
    python train_memory_local.py
    python -m pytest -q tests/test_cms_continuity.py tests/test_vi_qa_datasets.py
    python compare_local.py ketqua.json

Lệnh đầu ghi lại trọng số bộ xếp hạng. F1 nhãn liên quan trên 9.463 cặp là 0,71839. Điểm này không đo khả năng trả lời. Nếu đã có encoder Struct-HOPE riêng, hai cờ --vi-qa-max-train-pairs 0 --vi-qa-max-val-pairs 0 được hỗ trợ cùng --include-vi-qa khi gọi python -m src.unified_encoder.train_heads. Dùng mặc định 8000/1600 khi hạn chế bộ nhớ. Chưa chạy lại toàn bộ encoder.

Kết quả local_results/cms36.json với PYTHONHASHSEED=42 và hash cục bộ. So với post42.json của lần trước, hybrid giữ 93/109 ý khớp chuỗi và 30/30 câu có ít nhất một tài liệu đúng trong top 5. Đặt CMS_EVAL_MODE=pure_sa_cms rồi so sánh CMS_LOCAL_RANKER=0 và 1. Cả hai đạt 64/109 (pure0.json, pure1.json). Trường empty chỉ báo danh sách nguồn trống, không đo được từ chối ở chế độ thuần. Đây là bộ kiểm thử hồi quy, chưa phải đánh giá độc lập.

## Kiểm tra từ chối trong pure_sa_cms
pure0.json và pure1.json là hai lần đo trước khi thêm kiểm tra cụm từ. Bản cuối dùng pure_guard.json. Với câu từ 8 từ, yêu cầu ít nhất một dòng hồi tưởng chứa 20% cặp từ liên tiếp của câu hỏi. Ngưỡng được chọn trên chính tập 36 câu. Trước khi thêm kiểm tra, hệ thống trả lời cả 6 câu ngoài phạm vi. Sau khi thêm, từ chối đúng 6/6 và từ chối nhầm 2/30 câu có đáp án (q13, q17). Vẫn khớp 64/109 ý. Câu diễn đạt khác tài liệu dễ bị từ chối. Cần tập kiểm tra độc lập để đánh giá khả năng tổng quát. Dùng hybrid_sa_cms cho hỏi đáp thông thường.
