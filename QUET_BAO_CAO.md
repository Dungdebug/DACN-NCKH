# Quét báo cáo Word

Dùng hướng dẫn cài đặt trong BAT_DAU.md. Chạy python run_chatbot.py và mở http://127.0.0.1:8000. Tải lên bản DOCX, chỉ bật tệp cần hỏi, chọn Xem cấu trúc. Dùng hybrid_sa_cms để tra mục, hình và bảng theo số. Nếu đã nạp bằng phiên bản cũ, hãy mở trong thư mục giải nén mới và tải lại bản Word gốc.

Các câu tra cứu mẫu

- Chương 2 gồm những mục nào?
- Nội dung mục 3.2.4
- Hình 3.3 là gì?
- Bảng 2.1
- Mục 2.10 nói về gì?

Chương trả về danh sách mục trực tiếp. Mục trả về trích đoạn theo thứ tự tài liệu (giới hạn khoảng 16.000 ký tự). Hình trả về chú thích. Bảng kèm dữ liệu khi tìm thấy đúng một khối bảng trong cùng mục. Nếu kết quả trùng số giữa các tài liệu, hãy chỉ bật một tệp. Những câu hỏi khác đi qua hệ thống QA hiện có.

## Xuất cấu trúc trực tiếp

    python scan_report.py "duong-dan/bao-cao.docx" --out scan_output

Mở report.html trong trình duyệt để xem mục lục và hình ảnh nhúng cục bộ, report.md để xem văn bản, structure.json để phân tích cây. Mỗi nút có id, parent, level, title, path và blocks. Mỗi khối có type, text và media. Không tự động đưa tài liệu xuất ra vào tập train. Bản HTML chứa nội dung nguồn, chỉ chia sẻ khi được phép.

## Quy tắc và giới hạn

Trình đọc OOXML lọc mục lục theo style, phân biệt chú thích với tiêu đề, giữ dấu đầu dòng và vị trí ảnh DrawingML. Báo cáo có từ hai tiêu đề chương được nhận diện sẽ được phân cấp theo số chương và số mục. Tiêu đề in đậm không đánh số trong thân chương được coi là mục con của mục đánh số gần nhất. Chương không có đoạn riêng vẫn được dựng lại từ đường dẫn mục con. Không tự suy đoán số trang Word, nội dung công thức trong ảnh hoặc dữ liệu chỉ có trong ảnh. Tệp PDF tiếp tục dùng quy trình riêng. Bộ quét không tái tạo nguyên bản bố cục in.

Trên báo cáo mẫu nhận được 4 chương, 32 mục và tiểu mục đánh số, 19 chú thích hình, 1 bảng với 10 dòng dữ liệu và 29 ảnh nhúng riêng biệt. Kiểm tra thêm khi tài liệu có mục lục gõ tay, đánh số tự động hoặc bảng lồng nhau.
