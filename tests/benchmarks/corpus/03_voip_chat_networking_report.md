# Chương 1. Kiến trúc mạng truyền thông thời gian thực (Real-Time Communication)

## 1.1. Giao thức báo hiệu và truyền tải đa phương tiện

Hệ thống Nhắn tin Bảo mật và Gọi thoại VoIP nội bộ được thiết kế cho mạng doanh nghiệp và khuôn viên trường đại học, đảm bảo độ trễ thấp, khả năng vượt tường lửa NAT và bảo mật truyền dẫn không phụ thuộc máy chủ thương mại bên ngoài.

### 1.1.1. Giao thức SIP (Session Initiation Protocol) và WebRTC

Giao thức SIP đảm nhiệm vai trò thiết lập, điều chỉnh và kết thúc phiên gọi thoại giữa các thiết bị đầu cuối, hoạt động trên cổng UDP/TCP 5060 cho lưu lượng chuẩn và cổng TLS 5061 khi bật mã hóa kênh báo hiệu. Thông số phiên được thương lượng thông qua SDP (Session Description Protocol), kết hợp bộ công cụ ICE/STUN/TURN của WebRTC để xuyên qua các lớp định tuyến NAT phức tạp.

### 1.1.2. Truyền tải âm thanh RTP và SRTP

Dữ liệu thoại thời gian thực được đóng gói qua giao thức RTP và bảo vệ ở tầng vận chuyển bằng SRTP (Secure Real-time Transport Protocol) sử dụng mã hóa AES-CM-128 kết hợp xác thực toàn vẹn gói tin HMAC-SHA1. Hệ thống lựa chọn codec âm thanh Opus với độ dài khung mặc định 20 ms và dải bitrate linh hoạt từ 6 kbps (thoại băng hẹp) đến 510 kbps (âm thanh chất lượng phòng thu).

## 1.2. Cơ chế mã hóa đầu cuối cho tin nhắn (End-to-End Encryption - E2EE)

Kênh nhắn tin văn bản và chia sẻ tệp tin triển khai cơ chế mã hóa đầu cuối (End-to-End Encryption - E2EE) dựa trên kiến trúc Signal Protocol. Quá trình thiết lập phiên sử dụng giao thức thỏa thuận khóa X3DH trên đường cong elliptic Curve25519 và duy trì tính bí mật chuyển tiếp hoàn hảo (Perfect Forward Secrecy) thông qua thuật toán Double Ratchet. Máy chủ trung chuyển chỉ lưu giữ bản mã tạm thời để đồng bộ thiết bị ngoại tuyến và hoàn toàn không lưu trữ nội dung bản rõ (plaintext).

# Chương 2. Tối ưu chất lượng dịch vụ mạng (Quality of Service - QoS)

## 2.1. Các chỉ số đánh giá chất lượng thoại VoIP

Để đảm bảo trải nghiệm đàm thoại rõ ràng trong môi trường mạng hỗn hợp LAN và di động, hệ thống giám sát liên tục bốn chỉ số chất lượng dịch vụ (QoS) theo khuyến nghị ITU-T G.114:

- **Độ trễ một chiều (One-way Latency):** Ngưỡng khuyến nghị nghiêm ngặt dưới 150 ms để đảm bảo hội thoại tự nhiên không bị chồng tiếng; khoảng từ 150 ms đến 300 ms vẫn chấp nhận được nhưng người nghe bắt đầu cảm nhận độ trễ.
- **Biến thiên độ trễ (Jitter):** Cần duy trì ổn định dưới 30 ms thông qua bộ đệm thích ứng (Adaptive Jitter Buffer) nhằm tránh hiện tượng giật cục hoặc méo tiếng.
- **Tỷ lệ mất gói (Packet Loss Rate):** Yêu cầu giữ dưới 1% trong điều kiện vận hành chuẩn; khi mất gói tăng nhẹ đến 3%, codec Opus tự động kích hoạt sửa lỗi tiến (FEC - Forward Error Correction) để khôi phục khung âm thanh.
- **Chỉ số MOS (Mean Opinion Score):** Kết quả đo thực nghiệm đạt 4.15/5.0 trong mạng LAN nội bộ và 3.85/5.0 khi thực hiện cuộc gọi qua mạng di động 4G.

## 2.2. Phát hiện hoạt động giọng nói (Voice Activity Detection - VAD)

Module phát hiện hoạt động giọng nói (Voice Activity Detection - VAD) sử dụng bộ phân tích năng lượng khung tín hiệu kết hợp độ phẳng phổ (spectral flatness) của WebRTC VAD nhằm phân biệt chính xác đoạn có tiếng nói và khoảng lặng nền. Khi người dùng ngừng nói, hệ thống tạm dừng truyền gói âm thanh và chỉ gửi gói nhiễu nền tiện nghi (Comfort Noise - SID), giúp tiết kiệm trung bình 38% băng thông mạng trên toàn bộ các phiên gọi nhóm đông người.
