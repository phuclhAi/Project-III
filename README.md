# Project III

Ứng dụng Android và quy trình thử nghiệm 10 mô hình all-in-one image restoration
trong Bảng III của bài khảo sát. **Dự án đang hoàn thiện; chưa đủ 10 mô hình để
cài và chạy trên điện thoại.**

- **MIRAGE Small 5D**: đã chuyển TFLite FP32 128×128, đối chiếu với PyTorch trên
  3 mẫu tổng hợp và 1 ảnh mờ sương. Mô hình và golden output đi kèm mã Android.
- **BaryIR 5D**: đã chuyển TFLite FP32 128×128 và đạt cả 3 phép đối chiếu với
  PyTorch. Mô hình có trong APK đầy đủ cục bộ; file TFLite 216 MB được giữ ngoài Git.
- **APK thử nghiệm**: build và ký debug thành công; cho chọn ảnh, so trước/sau,
  đo suy luận CPU và xuất CSV.
- **Thiết bị thật**: chưa kiểm tra; cần điện thoại Android 8 trở lên.
- **8 mô hình khác**: đang chuyển đổi hoặc thiếu checkpoint/code đúng cấu hình;
  xem trạng thái từng mô hình bên dưới.

[Hướng dẫn cài và sử dụng bằng tiếng Việt](README_VI.md) ·
[Bảng kiểm tra đủ 10 mô hình](research/MODELS.md) ·
[Notebook Colab](colab/MIRAGE_to_TFLite.ipynb)

## Tải APK

[Bản phát hành v0.1.0-demo — mới hoàn thành 2/10 mô hình](https://github.com/phuclhAi/Project-III/releases/tag/v0.1.0-demo)

- [APK đầy đủ: MIRAGE + BaryIR, khoảng 287 MB](https://github.com/phuclhAi/Project-III/releases/download/v0.1.0-demo/ir-lab-debug.apk)
- [APK nhẹ: chỉ MIRAGE, khoảng 71 MB](https://github.com/phuclhAi/Project-III/releases/download/v0.1.0-demo/ir-lab-mirage-debug.apk)

Repo riêng tư: cần đăng nhập GitHub bằng tài khoản có quyền truy cập để tải.
Các file TFLite riêng, golden output, bundle Colab và SHA256 cũng nằm trong bản
phát hành. Đây là APK debug để thử nghiệm, chưa kiểm tra trên điện thoại thật.

## Chạy bản thử

Trên máy đã chuẩn bị, APK đầy đủ 2 mô hình nằm ở `artifacts/ir-lab-debug.apk`
(khoảng 287 MB). APK MIRAGE nhẹ ở `artifacts/ir-lab-mirage-debug.apk` (khoảng 71 MB).

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\install_android.ps1 -SmokeTest
```

Với bản clone mới, build bằng Java 22 và Python 3.11 trở lên:

```powershell
python tools/bootstrap_android.py
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\setup_android.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\build_android.ps1
```

Bản clone có sẵn binary MIRAGE. Để thêm BaryIR đã chuyển và kiểm tra mà không
phải chuyển lại, tải 2 assets BaryIR rồi build lại:

```powershell
gh release download v0.1.0-demo --repo phuclhAi/Project-III --pattern 'baryir_5d_128_fp32.tflite*' --dir android/app/src/main/assets/models --clobber
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\build_android.ps1
```

Để tạo bundle Colab hoặc tái lập chuyển đổi, khôi phục source theo commit đã
ghi lại, sau đó đóng gói:

```powershell
python tools/fetch_sources.py --models MIRAGE
python tools/package_colab.py
```

Các checkpoint gốc nhiều GB, SDK, môi trường Python và APK được giữ ngoài Git.
Model MIRAGE đã kiểm tra được giữ trong assets; BaryIR vượt giới hạn file Git
thông thường nên được cung cấp qua APK hoặc chuyển lại theo hướng dẫn. Các kết quả kiểm tra nhỏ nằm ở
`research/reports/`. Nguồn và phiên bản của tác giả được ghi trong
`research/source-lock.json`; tải source mặc định giữ đúng các commit này.

## Phạm vi bản thử

Ảnh được cắt vuông ở giữa và thu về 128×128. Số đo CPU không đại diện cho ảnh
nguyên kích thước hay kết quả trên mọi điện thoại. Đối chiếu PyTorch/TFLite kiểm
tra việc chuyển runtime; đánh giá PSNR/SSIM trên benchmark còn là bước riêng.
