# SA-CMS cục bộ cho Word và PDF

Giải nén vào thư mục mới. Trên Windows với Python 3.12, mở PowerShell tại thư mục chứa run_chatbot.py.

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements_local.txt
    .venv\Scripts\python run_chatbot.py

Mở http://127.0.0.1:8000. Lần đầu cần cài thư viện hoặc dùng kho wheel nội bộ. Web chạy cục bộ, tắt đăng nhập Google và kiểm tra mạng ngoài. Giữ địa chỉ loopback trên máy cá nhân. Tài liệu đã nạp và lịch sử có thể lưu trên máy. Gói giữ nguyên hai tệp mẫu của bạn trong webapp/uploads. Chỉ bật tài liệu cần hỏi. Chọn Xem cấu trúc, mở mục để kiểm tra đoạn tóm tắt, rồi đưa tên mục vào ô hỏi và bổ sung câu hỏi. Kiểm tra trích dẫn trước khi dùng số liệu.

## Cấu trúc và học máy

- DOCX dùng XML, Heading và outline đến cấp 6. Khi bỏ cấp, chọn tổ tiên gần nhất. Các mục cùng tên được phân biệt trước khi lập bộ nhớ. Truy xuất từ khóa dùng đường dẫn tổ tiên. Mục chỉ có tiêu đề có thể chỉ xuất hiện trong đường dẫn của mục con.
- PDF dùng PyMuPDF để lấy cỡ chữ tương đối, nét đậm, vị trí và phát hiện dòng lặp ở mép trang. Hồi quy logistic có trọng số lớp dùng 12 đặc trưng để hỗ trợ nhận diện tiêu đề chưa đánh số. Phân cấp theo quy tắc cỡ chữ. Kiểm tra số trang theo đoạn. PDF scan cần OCR cục bộ tương thích, độ chính xác với scan và bảng nhiều cột chưa được kiểm chứng.
- Mô hình layout_weights.json học từ 855 dòng với 126 nhãn tiêu đề do bộ quy tắc tự tạo từ PDF bài báo và DOCX chuyên ngành. Nhãn có thể sai. Mỗi lần tải tài liệu web cập nhật chỉ mục và bộ nhớ. Huấn luyện trọng số là bước riêng. Chạy trong môi trường đã cài thư viện, sao lưu tệp trọng số trước khi thay thế.

    python train_layout_local.py 2512.24695v1.pdf webapp/uploads/BAOCAOCHUYENNGANH.docx
    python benchmark_structure.py

Khởi động lại server để nạp trọng số mới. Loại tài liệu kiểm thử khỏi tập học. Gói đầu vào có heads.pt nhưng thiếu checkpoints/struct_hope_sft/best.pt và checkpoints/struct_hope/best.pt. Mặc định dùng hash khi thiếu encoder. Không huấn luyện lại Struct-HOPE hoặc các Head. Không cần LLM.

## Đối chứng

So sánh với NCKH-DACN.zip trước chỉnh sửa. Dùng cùng Python, backend hash, 5 tài liệu Markdown và 36 câu. Trên PowerShell chạy các lệnh sau trong mỗi bản, chép compare_local.py và benchmark_structure.py sang bản trước để đo.

    $env:PYTHONHASHSEED="42"
    $env:OMP_NUM_THREADS="1"
    python compare_local.py ketqua.json
    python benchmark_structure.py

Trong local_results, pre42.json và post42.json chứa câu trả lời từng mục. Số ý khớp chuỗi sau chuẩn hóa Unicode, hoa thường và khoảng trắng tăng từ 91 lên 93 trên 109. Toàn bộ chênh lệch ở q04. Cả hai tìm thấy ít nhất một tài liệu đúng trong 5 nguồn đầu ở 30/30 câu có đáp án và trả về không nguồn ở 6/6 câu ngoài phạm vi. Không nguồn chưa tự chứng minh câu trả lời từ chối đúng. Bộ này đã dùng để rà lỗi, cần kiểm định thêm trên dữ liệu độc lập.

Hai tệp structure ghi kiểm thử tổng hợp. Số mục vùng có tóm tắt tách đúng tăng 0 lên 2 trên 2, tiêu đề Word cấp 4 từ 0 lên 1, tiêu đề PDF đúng trang từ 0 lên 3 trên 3. Câu hỏi thiếu năm chuyển sang không trích dẫn. Không ngoại suy điểm này thành độ chính xác chung.

Chạy python check_local.py trên bản sao dùng thử vì kiểm thử tạo tài liệu mẫu và lịch sử. Kiểm tra chat và stream, API mục lục và chặn Google. Bộ lọc bằng chứng tập trung vào câu hỏi số liệu ngắn có năm và danh sách rõ ràng. Với câu khó, kiểm tra nguồn vì có thể thiếu ý hoặc nhầm số. Các báo cáo cũ trong .research và results là dữ liệu lịch sử.
