# StructQA • Hỏi đáp cục bộ theo cấu trúc tài liệu

Bản nghiên cứu xây trên bộ đọc tài liệu và SA-CMS của dự án cải tiến. Khởi chạy mặc định dùng xếp hạng thống kê tự huấn luyện, bộ nhớ ba thang và trích nguyên văn có nguồn. Không cần khóa API, máy chủ mô hình, mô hình ngôn ngữ huấn luyện sẵn hoặc GPU. Hai tệp trọng số đã nằm trong thư mục offline.

## Cài đặt nhanh trên Windows

Giải nén, mở PowerShell trong thư mục có run_chatbot.py. Dùng Python 3.12, khuyến nghị tạo môi trường mới.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-offline.txt
.\.venv\Scripts\python.exe run_chatbot.py
```

## Linux hoặc macOS

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-offline.txt
python run_chatbot.py
```

Mở http://127.0.0.1:8000 trên cùng máy. Nếu cổng đang bận, thêm `--port 8080` và mở cổng tương ứng. Việc tải thư viện lúc cài cần Internet nếu chưa có gói cục bộ. Sau cài đặt, luồng hỏi đáp hoạt động ngoại tuyến.

## Quét và hỏi

1. Chọn **Thêm tài liệu**. Hỗ trợ PDF, DOCX, TXT, Markdown đến 32 MiB mỗi tệp. Chờ tên tệp và trạng thái xuất hiện. Kiểm tra cảnh báo trang trống, OCR và trang lỗi.
2. Mặc định mọi tài liệu đang bật đều có thể được tra cứu. Tắt những tệp không liên quan khi hai tài liệu trùng chủ đề. Câu trả lời trích đoạn từ nguồn. Nhấn đường dẫn dưới câu trả lời để lấy đúng tệp gốc. Số đoạn đếm theo khối đã trích xuất. DOCX được tính là một đơn vị vì không có số trang ổn định.
3. Hỏi cụ thể, chẳng hạn “Cơ sở dữ liệu được quản lý bằng công cụ nào?”. Hỏi tiếp bằng “Còn chi phí vận chuyển?” hoặc “Mục đó ...”. Chọn **Lịch sử trò chuyện** để mở lại phiên. Giao diện nạp 30 lượt gần nhất của mỗi phiên. Câu hỏi cũ được lưu trong SQLite.
4. Khi nạp tệp trùng tên, phiên bản mới được kích hoạt sau khi đọc thành công. Dùng **Khôi phục** để chuyển về bản cũ. Nạp lại đúng tên và nội dung sẽ dùng phiên bản đã có. Nếu OCR trước đó thiếu, dùng tên mới để quét lại. Tắt không xóa lịch sử hoặc dữ liệu.
5. Sao lưu thường xuyên ra ổ khác. Bản sao chứa tài liệu và hội thoại dạng rõ. Đây là ứng dụng cá nhân chạy trên máy riêng, không có phân quyền giữa người dùng. Không đưa cổng hoặc bản sao chứa tài liệu riêng lên mạng.

### OCR

Cài Tesseract 5 trên máy và thêm thư mục chứa tesseract vào PATH. Cài cả gói ngôn ngữ vie và eng. Trên Ubuntu dùng `sudo apt install tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng`. Trên Windows kiểm tra bằng `tesseract --list-langs`. Có thể đặt TESSDATA_PREFIX đến thư mục có các tệp traineddata.

PDF tự thử OCR trên trang có dưới 15 ký tự đọc được. DOCX dưới 100 ký tự sẽ thử OCR ảnh PNG/JPG/TIFF/BMP trong kho Word theo thứ tự lưu ảnh, không suy ra số trang. DOCX nhiều chữ có ảnh, PDF hỗn hợp hoặc bố cục phức tạp có thể thiếu thông tin. Nên xuất phần ảnh thành PDF riêng. Kiểm tra số tiền, ngày tháng, bảng và công thức trên bản gốc.

### Sao lưu và phục hồi

Dùng nút **Tải bản sao lưu SQLite**. Mặc định dữ liệu đặt tại local_data/library.sqlite. Không sao chép riêng tệp này khi đang chạy vì còn nhật ký WAL. Chỉ dùng bản sao tin cậy. Dừng dịch vụ, phục hồi sang một thư mục mới chưa tồn tại, rồi chỉ định thư mục đó ở mỗi lần chạy.

```powershell
.\.venv\Scripts\python.exe -m offline.restore structqa-backup.sqlite restored
$env:STRUCTQA_HOME = "$PWD\restored"
.\.venv\Scripts\python.exe run_chatbot.py
```

Trên Linux dùng `python -m offline.restore structqa-backup.sqlite restored` rồi `STRUCTQA_HOME="$PWD/restored" python run_chatbot.py`. Lệnh kiểm tra cấu trúc, khóa ngoại và mã SHA-256 của tệp nguồn. Bản gốc vẫn ở thư mục cũ. Dung lượng tăng theo số phiên bản. Thư viện từ ứng dụng cũ không tự nhập, hãy nạp lại tệp cần dùng.

## Tái lập nghiên cứu

Xem **BAO_CAO.md** về phạm vi, số liệu, các ca sai và giới hạn. Phần này dành cho người muốn chạy lại phép đo. Trong môi trường riêng, cài `python -m pip install -r research/requirements.txt`. PyTorch dùng cho so sánh với phiên bản trước. Không cần PyTorch để chạy giao diện mới. Máy kiểm thử dùng Python 3.12, scikit-learn 1.10, pyarrow 27, numpy 2.5.5.

```bash
python -m pytest -q research/test_offline.py
python -m research.suite
```

Tải hai tệp dữ liệu từ [UIT-ViQuAD 2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0/tree/main/data), đặt ở thư mục dự án với tên train.parquet và validation.parquet. Tuân thủ điều kiện sử dụng của bộ dữ liệu. Không gửi tài liệu riêng đi huấn luyện. Bộ dữ liệu này gồm văn bản có nhãn, không có trọng số LLM.

```bash
python -m research.train train.parquet
python -m research.pairwise train.parquet
python -m research.evaluate train.parquet validation.parquet
python -m research.suite
```

Hai lệnh huấn luyện ghi đè offline/ranker.json và offline/pairwise.json. Sao chép trước khi thay đổi. Dừng và mở lại dịch vụ để dùng trọng số mới. Lệnh evaluate chỉ đo truy xuất theo cặp trên các đoạn đã tách sẵn. Lệnh suite đo toàn bộ luồng trả lời trên bộ nội bộ.

## Phần dự án trước

run_legacy.py, README-legacy.md, webapp, src, nested_learning, scripts, docs và kết quả cũ được giữ để đối chiếu. Các hướng dẫn, Dockerfile và số liệu cũ thuộc nhánh nghiên cứu trước. Không dùng chúng để cài bản ngoại tuyến. Gói không mang theo .git, checkpoint cũ, dữ liệu huấn luyện lớn hoặc tệp đã tải lên của người dùng. Không ghi đè Google Drive. Máy chủ mới tái sử dụng webapp/doc_parser.py, webapp/cms_memory.py và hàm embedding băm cục bộ trong webapp/vector_store.py.
