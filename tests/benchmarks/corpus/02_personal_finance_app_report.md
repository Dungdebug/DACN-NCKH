# Chương 1. Tổng quan đề tài Quản lý Tài chính Cá nhân

## 1.1. Bối cảnh và mục tiêu hệ thống

Trong bối cảnh thanh toán không dùng tiền mặt và ví điện tử ngày càng phổ biến, sinh viên và người đi làm trẻ thường gặp khó khăn khi theo dõi dòng tiền hàng ngày trên nhiều tài khoản khác nhau. Đề tài xây dựng Ứng dụng Quản lý Tài chính Cá nhân (Personal Finance Management App) nhằm số hóa quy trình ghi chép thu chi, kiểm soát ngân sách định kỳ và hình thành thói quen tiết kiệm kỷ luật.

Hệ thống tích hợp mô hình phân bổ ngân sách theo quy tắc 50/30/20 làm mặc định cho người dùng mới: 50% thu nhập dành cho nhu cầu thiết yếu (nhà ở, ăn uống, đi lại), 30% cho mong muốn cá nhân (giải trí, mua sắm) và 20% cho tiết kiệm và đầu tư dài hạn. Người dùng có thể tùy chỉnh tỷ lệ này theo từng tháng.

## 1.2. Đối tượng sử dụng và phạm vi nghiên cứu

Đối tượng mục tiêu của ứng dụng là cá nhân có thu nhập từ lương, học bổng hoặc công việc tự do tại Việt Nam. Phạm vi đồ án tập trung vào ứng dụng di động đa nền tảng hỗ trợ ghi nhận giao dịch ngoại tuyến (offline-first), đồng bộ hóa đám mây an toàn và trực quan hóa xu hướng chi tiêu theo danh mục, không bao gồm chức năng chuyển tiền trực tiếp hay môi giới chứng khoán.

# Chương 2. Phân tích thiết kế hệ thống (System Analysis and Design)

## 2.1. Yêu cầu chức năng chính (Functional Requirements)

Hệ thống được thiết kế theo hướng mô-đun hóa thành ba nhóm chức năng cốt lõi đáp ứng đầy đủ chu trình quản lý tài chính cá nhân:

### 2.1.1. Quản lý thu chi và phân loại ví

Người dùng có thể tạo nhiều nguồn tiền độc lập như tiền mặt, tài khoản ngân hàng và ví điện tử. Mỗi giao dịch ghi nhận đầy đủ số tiền, thời điểm phát sinh, danh mục (ăn uống, hóa đơn, giáo dục, y tế), ghi chú và ảnh chụp hóa đơn đính kèm để đối chiếu.

### 2.1.2. Lập ngân sách định mức và cảnh báo vượt chi

Chức năng ngân sách cho phép thiết lập hạn mức chi tiêu theo tháng hoặc theo tuần cho từng danh mục cụ thể. Hệ thống tự động kích hoạt hai mốc cảnh báo qua thông báo đẩy (Push Notification): cảnh báo sớm khi mức chi chạm ngưỡng 80% định mức và cảnh báo đỏ bắt buộc khi chạm hoặc vượt ngưỡng 100% ngân sách đã cài đặt.

### 2.1.3. Đồng bộ hóa sao kê ngân hàng và báo cáo trực quan

Ứng dụng hỗ trợ nhập tệp sao kê ngân hàng định dạng CSV/Excel để tự động gom nhóm giao dịch định kỳ. Bảng điều khiển báo cáo cung cấp biểu đồ tròn phân bổ chi tiêu, biểu đồ cột so sánh thu chi 6 tháng gần nhất và xuất báo cáo tổng hợp định dạng PDF.

## 2.2. Kiến trúc phần mềm và Cơ sở dữ liệu

Ứng dụng áp dụng kiến trúc Client-Server tách biệt rõ ràng giữa giao diện và xử lý nghiệp vụ:

- **Ứng dụng di động (Frontend):** Phát triển bằng Flutter hỗ trợ đồng thời Android và iOS, sử dụng cơ sở dữ liệu cục bộ SQLite để lưu tạm giao dịch khi không có kết nối Internet.
- **Máy chủ API (Backend):** Xây dựng bằng FastAPI (Python) kết nối với cơ sở dữ liệu quan hệ PostgreSQL 16 nhằm đảm bảo tính toàn vẹn ACID cho sổ cái giao dịch.
- **Bảo mật và Xác thực (Security & Authentication):** Sử dụng cơ chế JWT ký bằng thuật toán HS256 với thời hạn Access Token là 15 phút và Refresh Token là 7 ngày; toàn bộ dữ liệu nhạy cảm như số tài khoản và ghi chú hóa đơn được mã hóa bằng chuẩn AES-256 trước khi lưu trữ.

## 2.3. Kiểm thử và đánh giá hiệu năng ứng dụng

Quá trình kiểm thử tự động và kiểm thử tải được thực hiện trên môi trường staging trước khi nghiệm thu đồ án:

- **Kiểm thử chức năng:** Thực thi tổng cộng 120 test cases (bao gồm kiểm thử đơn vị và kiểm thử tích hợp API), đạt tỷ lệ thành công 98.3% ở lần chạy cuối sau khi khắc phục lỗi đồng bộ múi giờ.
- **Kiểm thử hiệu năng và chịu tải:** Thời gian phản hồi API trung bình đạt 42 ms ở các truy vấn sổ giao dịch; kịch bản giả lập bằng Locust xác nhận hệ thống đáp ứng ổn định 500 người dùng đồng thời (concurrent users) trong 15 phút liên tục với tỷ lệ lỗi máy chủ 5xx bằng 0%.
