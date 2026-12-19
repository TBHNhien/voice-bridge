# Voice Bridge — Speech to Text (Tiếng Việt & English)

Ứng dụng web chuyển giọng nói đầu vào (ghi âm trực tiếp từ Micro hoặc tải file âm thanh/video) thành văn bản đầu ra **đồng thời cả Tiếng Việt và Tiếng Anh**, chạy hoàn toàn độc lập bằng Docker Compose.

## Tính năng
- **Ghi âm trực tiếp từ Micro** (có xem bản nháp trực tiếp trên Chrome/Edge) hoặc **tải file âm thanh/video** (`.mp3`, `.wav`, `.m4a`, `.webm`, `.ogg`, `.mp4`).
- **3 chế độ xử lý linh hoạt:**
  1. **Nội bộ VPS (Mặc định — Miễn phí, không cần API key):** `faster-whisper` (`small`, `int8`, giới hạn 2 CPU / 2 GB RAM để không ảnh hưởng dự án khác) + dịch song ngữ tự động.
  2. **Groq API (< 1 giây):** Dùng `whisper-large-v3-turbo` + `llama-3.3-70b-versatile`.
  3. **Gemini API:** Dùng `gemini-2.5-flash` xuất song ngữ Việt & Anh trong 1 lần gọi.
- **Tách biệt hoàn toàn:** Cài tại `/opt/voice-bridge`, port nội bộ `127.0.0.1:3100`, đi kèm container Cloudflare Quick Tunnel riêng (`voice-bridge-tunnel`) để có sẵn HTTPS cho phép bật Micro ngay lập tức.

## Triển khai trên VPS (tách biệt tại `/opt/voice-bridge`)
```bash
git clone https://github.com/TBHNhien/voice-bridge.git /opt/voice-bridge
cd /opt/voice-bridge
docker compose up -d --build
# Lấy link HTTPS để mở trên trình duyệt / điện thoại:
docker logs voice-bridge-tunnel 2>&1 | grep trycloudflare.com
```
