# Chương 1. Cơ sở lý thuyết Trí tuệ nhân tạo (Artificial Intelligence)

## 1.1. Khái niệm và lịch sử phát triển Trí tuệ nhân tạo

Trí tuệ nhân tạo (Artificial Intelligence - AI) là lĩnh vực khoa học máy tính nghiên cứu việc xây dựng các hệ thống có khả năng thực hiện những tác vụ đòi hỏi trí thông minh của con người như nhận thức, suy luận, học hỏi, hiểu ngôn ngữ và ra quyết định. Khái niệm nền tảng được khởi xướng từ phép thử Turing (Turing Test) của Alan Turing năm 1950 và chính thức trở thành ngành nghiên cứu độc lập tại Hội nghị Dartmouth năm 1956.

Trong lịch sử phát triển, Trí tuệ nhân tạo chuyển dịch từ cách tiếp cận biểu tượng dựa trên luật logic cứng (Symbolic AI / Expert Systems) sang cách tiếp cận thống kê dựa trên dữ liệu lớn. Sự kết hợp giữa năng lực tính toán song song của GPU, tập dữ liệu quy mô lớn và thuật toán tối ưu hiện đại đã thúc đẩy các bước tiến vượt bậc trong giai đoạn từ năm 2012 đến nay.

## 1.2. Học máy (Machine Learning)

Học máy (Machine Learning - ML) là một nhánh trọng tâm của Trí tuệ nhân tạo cho phép hệ thống tự học quy luật từ dữ liệu huấn luyện mà không cần lập trình tường minh từng điều kiện xử lý. Hiệu năng của mô hình học máy được đo lường thông qua khả năng tổng quát hóa trên dữ liệu mới chưa từng thấy.

### 1.2.1. Phân loại các phương pháp Học máy

Các thuật toán Học máy truyền thống và hiện đại thường được phân chia thành ba nhóm phương pháp chính dựa trên bản chất dữ liệu và tín hiệu phản hồi:

- **Học có giám sát (Supervised Learning):** Huấn luyện mô hình trên tập dữ liệu đã được gán nhãn đầu vào và đầu ra mục tiêu, tiêu biểu là bài toán phân loại (Classification) và hồi quy (Regression) với các thuật toán như SVM, Random Forest và Gradient Boosting.
- **Học không giám sát (Unsupervised Learning):** Khám phá cấu trúc ẩn trong dữ liệu chưa gán nhãn thông qua phân cụm (Clustering như K-Means, DBSCAN) hoặc giảm chiều dữ liệu (PCA, UMAP).
- **Học tăng cường (Reinforcement Learning):** Tác tử (Agent) tương tác liên tục với môi trường và tối ưu hóa chính sách hành động để cực đại hóa phần thưởng tích lũy dài hạn (Cumulative Reward).

## 1.3. Học sâu (Deep Learning)

Học sâu (Deep Learning - DL) là một phân nhánh chuyên sâu của Học máy sử dụng các mạng nơ-ron nhân tạo nhiều tầng ẩn (Deep Neural Networks) nhằm tự động học biểu diễn đặc trưng phân cấp từ dữ liệu thô. Quá trình huấn luyện dựa trên thuật toán lan truyền ngược sai số (Backpropagation) kết hợp với tối ưu hóa hạ gradient ngẫu nhiên (SGD, AdamW).

### 1.3.1. Kiến trúc mạng nơ-ron tích chập (Convolutional Neural Network - CNN)

Mạng nơ-ron tích chập (CNN) sử dụng các bộ lọc tích chập cục bộ và tầng gộp (Pooling) để khai thác bất biến tịnh tiến trong dữ liệu lưới hai chiều như hình ảnh. Các kiến trúc tiêu biểu như ResNet với kết nối tắt (Residual Connection) giúp giải quyết hiện tượng tiêu biến gradient khi tăng độ sâu mạng lên hàng trăm tầng.

### 1.3.2. Kiến trúc Transformer và cơ chế chú ý (Self-Attention)

Kiến trúc Transformer loại bỏ hoàn toàn cấu trúc hồi quy tuần tự của RNN/LSTM và thay thế bằng cơ chế tự chú ý đa đầu (Multi-Head Self-Attention). Nhờ khả năng mô hình hóa phụ thuộc tầm xa song song hóa hoàn toàn trên GPU, Transformer trở thành nền tảng cốt lõi cho các mô hình ngôn ngữ hiện đại và xử lý đa phương thức.

# Chương 2. Các lĩnh vực ứng dụng và đánh giá Trí tuệ nhân tạo

## 2.1. Các lĩnh vực ứng dụng tiêu biểu

Nhờ khả năng trích xuất đặc trưng mạnh mẽ, Trí tuệ nhân tạo và Học sâu được triển khai rộng rãi trong nhiều lĩnh vực công nghiệp và đời sống:

- **Thị giác máy tính (Computer Vision):** Ứng dụng trong nhận diện khuôn mặt, kiểm tra lỗi sản phẩm tự động, chẩn đoán ảnh y khoa và phát hiện vật thể thời gian thực (các mô hình họ YOLO đạt tốc độ 45 FPS trên GPU tầm trung).
- **Xử lý ngôn ngữ tự nhiên (Natural Language Processing - NLP):** Bao gồm dịch máy nơ-ron, tóm tắt văn bản tự động, phân tích cảm xúc, trích xuất thực thể có tên (NER) và hệ thống hỏi đáp truy xuất tài liệu.
- **Hệ thống khuyến nghị (Recommender Systems):** Phân tích lịch sử tương tác để cá nhân hóa lộ trình học tập trực tuyến và gợi ý sản phẩm thương mại điện tử.
- **Điều khiển tự hành (Autonomous Systems):** Kết hợp cảm biến LiDAR, radar và thị giác lập thể để nhận thức môi trường và lập kế hoạch quỹ đạo an toàn cho xe tự lái và robot công nghiệp.

## 2.2. Ưu điểm và hạn chế của Học sâu

Khi đánh giá tính khả thi của việc triển khai Học sâu trong các bài toán thực tế, cần cân nhắc song song cả ưu điểm nổi bật và các hạn chế kỹ thuật:

- **Ưu điểm (Điểm mạnh):** Tự động trích xuất đặc trưng trực tiếp từ dữ liệu thô mà không cần kỹ sư thiết kế đặc trưng thủ công; đạt độ chính xác vượt trội trên dữ liệu phi cấu trúc quy mô lớn như hình ảnh, âm thanh và văn bản; hỗ trợ học chuyển giao (Transfer Learning) giúp tái sử dụng tri thức cho tác vụ miền hẹp.
- **Hạn chế:** Đòi hỏi tập dữ liệu huấn luyện gán nhãn quy mô lớn và sạch nhiễu; chi phí phần cứng GPU và điện năng huấn luyện cao; tính giải thích còn hạn chế (bài toán "hộp đen"), gây khó khăn khi kiểm định trong các lĩnh vực yêu cầu an toàn nghiêm ngặt.
