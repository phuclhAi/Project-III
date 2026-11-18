# Project III — Bản thử 2/10 mô hình

Dự án đang hoàn thiện. Bản này chuẩn bị được MIRAGE Small 5D và BaryIR 5D để
cài thử; chưa hoàn thành toàn bộ 10 mô hình, chưa kiểm tra trên điện thoại thật.

## Tải và cài

- `ir-lab-debug.apk`: khoảng 287 MB, chứa MIRAGE và BaryIR. Đây là bản đầy đủ
  của lần phát hành này.
- `ir-lab-mirage-debug.apk`: khoảng 71 MB, chỉ chứa MIRAGE, dùng khi muốn thử
  bản nhẹ trước.
- Yêu cầu Android 8 trở lên. Chép APK sang điện thoại và mở để cài, hoặc dùng
  `tools/install_android.ps1` sau khi bật USB debugging.
- Ứng dụng cắt ảnh vuông ở giữa rồi thu về 128×128; chạy CPU 4 luồng, có so ảnh
  trước/sau, phép kiểm tra golden output và xuất CSV thời gian xử lý.

## Đã kiểm tra

- MIRAGE: 3 mẫu tổng hợp và 1 ảnh mờ sương đạt đối chiếu PyTorch/TFLite.
- BaryIR: 3 mẫu tổng hợp đạt đối chiếu PyTorch/TFLite.
- APK build thành công, chữ ký xác minh được; hash model đóng gói khớp model
  đã kiểm tra. Một bản clone Git sạch cũng build thành công.
- Có chẩn đoán metadata Kotlin của thư viện LiteRT trong log lint, được ghi rõ
  trong README; báo cáo lint ghi 0 lỗi, 3 cảnh báo. Chưa xác nhận runtime trên
  thiết bị thật.

## Các assets khác

- Hai file `.tflite` để dùng riêng và các `.output.f32` để kiểm tra golden.
- `colab-input.zip`: bundle source và script cho notebook Colab trong repo.
- `verification.json`: kiểm tra nội dung APK và model.
- `SHA256SUMS.txt`: checksum của các assets.

Tám mô hình còn lại và các trở ngại hiện tại được ghi ở `research/MODELS.md`.
RamIR/D3Net chưa tìm thấy nguồn chính thức; AnyIR chưa có checkpoint; link
CyclicPrompt không truy cập được. Cat-AIR, DSwinIR, VLU-Net và DFPIR cần xử lý
chuyển đổi/tài nguyên tiếp.
