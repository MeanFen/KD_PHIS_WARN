# DỰ ÁN: ỨNG DỤNG TRÍ TUỆ NHÂN TẠO PHÁT HIỆN EMAIL PHISHING TIẾNG VIỆT
## 1. Giới thiệu tổng quan
Dự án nghiên cứu khoa học nhằm mục đích xây dựng hệ thống phát hiện thư điện tử lừa đảo (phishing email) tập trung vào ngữ cảnh tiếng Việt. Nhằm giải quyết rủi ro rò rỉ dữ liệu nhạy cảm của người dùng, dự án đề xuất kiến trúc xử lý cục bộ 100% tại máy khách (in-browser inference). Nội dung email sẽ được phân tích trực tiếp trên trình duyệt bằng tài nguyên phần cứng cá nhân, không thông qua bất kỳ máy chủ bên thứ ba nào, qua đó đảm bảo quyền riêng tư.
## 2. Mục tiêu nghiên cứu
- Thu thập và xây dựng bộ dữ liệu email phishing tiếng Việt có độ tin cậy cao.
- Huấn luyện và tinh chỉnh (fine-tune) mô hình ngôn ngữ xử lý văn bản tiếng Việt.
- Áp dụng kỹ thuật lượng tử hóa để chuyển đổi mô hình sang định dạng ONNX, tối ưu hóa kích thước và tốc độ suy luận.
- Phát triển tiện ích mở rộng vận hành mô hình AI thông qua WebAssembly/WebGPU.
## 3. Công nghệ dự kiến
- **Học máy & Huấn luyện:** Python, PyTorch, HuggingFace Transformers.
- **Tối ưu hóa mô hình:** ONNX Runtime, Optimum.
- **Tiện ích mở rộng:** JavaScript/TypeScript, Manifest V3, Transformers.js.


