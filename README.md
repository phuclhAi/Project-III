# Project III

Ứng dụng Android và quy trình thử nghiệm 10 mô hình all-in-one image restoration
trong Bảng III của bài khảo sát. **Dự án đang hoàn thiện; chưa đủ 10 mô hình để
cài và chạy trên điện thoại.**

- **MIRAGE Small 5D**: đã chuyển TFLite FP32 128×128, đối chiếu với PyTorch trên
  3 mẫu tổng hợp và 1 ảnh mờ sương. Mô hình và golden output đi kèm mã Android.
- **BaryIR 5D**: đã chuyển TFLite FP32 128×128 và đạt cả 3 phép đối chiếu với
  PyTorch. Mô hình có trong APK đầy đủ cục bộ; file TFLite 216 MB được giữ ngoài Git.
- **VLU-Net 5D**: đã chuyển toàn bộ nhánh OpenCLIP theo ảnh, adapter và mạng
  khôi phục. Cả 3 mẫu đối chiếu và kiểm tra trên A31 đều đạt; khoảng 12,4 giây/ảnh.
- **DFPIR 5D**: đã đạt 21/21 phép đối chiếu trên PC với 7 prompt chính thức.
  **Đủ 7/7 prompt PASS trên A31** bằng CPU builtin, khoảng 11,8 giây/ảnh.
  Gói tự chọn backend này vì XNNPACK trên A31 gây lệch ở σ50.
- **APK thử nghiệm**: build và ký debug thành công; cho chọn ảnh, so trước/sau,
  đo suy luận CPU và xuất CSV.
- **Thiết bị thật**: bốn mô hình 5D đều PASS trên Samsung Galaxy A31 SM-A315G,
  Android 12. Lượt thử CPU 4 luồng, 128×128: MIRAGE khoảng 4,15 giây/ảnh,
  BaryIR khoảng 13,47 giây/ảnh; mỗi mô hình 1 warmup + 3 lượt đo.
- **DSwinIR Rain100L**: đã PASS 3/3 mẫu trên PC và PASS trên A31, khoảng
  **40,36 giây/ảnh 128×128**; gói nhập khoảng 90,7 MB. Đây là bản **chỉ khử mưa**,
  chưa có trọng số 5D. Báo cáo: [dswinir-galaxy-a31.json](research/reports/dswinir-galaxy-a31.json).
- **Cat-AIR**: đã cài/chạy thử trên A31, khoảng 23,6 giây/ảnh nhưng FAIL đối chiếu
  PyTorch; gói thử được ẩn. RamIR, D³Net, AnyIR và CyclicPrompt vẫn thiếu trọng số
  truy cập được. Kết quả rà lại link và nguyên nhân nằm trong [bảng 10 mô hình](research/MODELS.md).

[Hướng dẫn cài và sử dụng bằng tiếng Việt](README_VI.md) ·
[Bảng kiểm tra đủ 10 mô hình](research/MODELS.md) ·
[Notebook Colab](colab/MIRAGE_to_TFLite.ipynb)

## Tải APK

[Gói bổ sung DSwinIR Rain100L — đã PASS trên A31](https://github.com/phuclhAi/Project-III/releases/tag/v0.2.1-rain-preview)
gồm gói `.model.zip` khoảng 90,7 MB, dùng với APK hiện tại; chỉ khử mưa.

[Bản v0.2.0-preview — 4/10 mô hình đã PASS trên A31](https://github.com/phuclhAi/Project-III/releases/tag/v0.2.0-preview)

- [APK IR Lab: có sẵn MIRAGE + BaryIR](https://github.com/phuclhAi/Project-III/releases/download/v0.2.0-preview/ir-lab-debug.apk)
- [Gói DFPIR, gồm 7 prompt và golden](https://github.com/phuclhAi/Project-III/releases/download/v0.2.0-preview/dfpir_5d_128_fp32.model.zip)
- [Gói VLU-Net, gồm cả CLIP theo ảnh và golden](https://github.com/phuclhAi/Project-III/releases/download/v0.2.0-preview/vlunet_5d_128_fp32.model.zip)

Trên điện thoại, cài APK rồi mở **Nhập mô hình .tflite hoặc gói .model.zip**,
chọn từng gói trong Download. Giữ nguyên file ZIP để ứng dụng tự nhập đủ mô hình,
prompt và golden. Không cần USB để tải/cài theo cách này.

[Bản phát hành v0.1.1-demo — 2/10 mô hình đã thử trên Galaxy A31](https://github.com/phuclhAi/Project-III/releases/tag/v0.1.1-demo)

- [APK đầy đủ v0.1.1: MIRAGE + BaryIR, khoảng 287 MB](https://github.com/phuclhAi/Project-III/releases/download/v0.1.1-demo/ir-lab-debug.apk)
- [APK nhẹ v0.1.0: chỉ MIRAGE, khoảng 71 MB](https://github.com/phuclhAi/Project-III/releases/download/v0.1.0-demo/ir-lab-mirage-debug.apk)

Repo riêng tư: cần đăng nhập GitHub bằng tài khoản có quyền truy cập để tải.
Các file TFLite riêng, golden output và bundle Colab nằm trong bản phát hành
v0.1.0-demo. Bản v0.1.1 có APK giữ màn hình sáng khi suy luận và báo cáo thử
Galaxy A31. Đây là kiểm tra triển khai trên một thiết bị, một ảnh golden tổng
hợp; đánh giá chất lượng trên benchmark và các điện thoại khác còn là bước riêng.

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
