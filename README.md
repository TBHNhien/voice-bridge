# Voice Bridge v2 — Ghi Âm & Chuyển Văn Bản Cuộc Họp Dài (Tiếng Việt & English)

Ứng dụng web chuyển giọng nói đầu vào (hỗ trợ **cuộc họp dài 2+ tiếng**) thành văn bản đầu ra **đồng thời cả Tiếng Việt và Tiếng Anh**, chạy hoàn toàn độc lập bằng Docker Compose.

## Tính năng v2 (Hỗ trợ họp dài 2–3 tiếng)
- **Ghi âm trực tiếp cuốn chiếu:** Tự động cắt và gửi từng đoạn `1 / 2 / 3 phút` một (giữ màn hình không ngủ bằng Wake Lock), hiện kết quả song ngữ nối tiếp kèm mốc thời gian `[00:00 - 02:00]`, tự lưu vào trình duyệt để không mất bài họp.
- **Upload file họp dài tới `350 MB`:** Tự chia nhỏ phần tải lên `20 MB` (không bao giờ dính giới hạn 100 MB hay timeout của Cloudflare), chạy nền cắt đoạn bằng `ffmpeg`, hiển thị thanh tiến độ `%` và xuất file biên bản `.md`.
- **Cơ chế tự động & thủ công dọn bộ nhớ trên VPS:**
  - Xóa file audio gốc **ngay lập tức** sau khi tách đoạn, và xóa từng đoạn `.wav` ngay sau khi chuyển sang chữ.
  - Tự động dọn job cũ quá `24 giờ` và giới hạn trần `1024 MB`.
  - Có nút **🗑️ Xóa từng Job** và **🧹 Dọn sạch bộ nhớ tạm VPS** ngay trên giao diện web.
- **3 chế độ xử lý:** Nội bộ VPS (`faster-whisper` miễn phí), **Groq API (<1s/đoạn — khuyên dùng cho họp 2 tiếng)**, hoặc **Gemini API**.
