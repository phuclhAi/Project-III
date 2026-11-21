# Thử mô hình khôi phục ảnh trên điện thoại Android

Đã đọc PDF trong dự án và đối chiếu đúng 10 mô hình thầy chọn ở Bảng III,
trang 12. Xem [bảng kiểm tra từng mô hình](research/MODELS.md) để biết nguồn,
checkpoint, cấu hình và việc còn vướng. Mô hình thử đầu tiên là **MIRAGE Small
5 tác vụ**, dùng checkpoint chính thức, không huấn luyện lại.

Kết quả hiện có: **2/10 mô hình đã chuyển TFLite** (MIRAGE Small 5D và BaryIR 5D);
checkpoint của 5 họ mô hình đã tải được, trong đó DSwinIR mới có bản single-task.
MIRAGE đã đạt 3 mẫu tổng hợp và 1 ảnh mờ sương trong đối chiếu PyTorch/TFLite.
APK đầy đủ 2 mô hình khoảng 287,3 MB; APK MIRAGE nhẹ khoảng 70,8 MB ở
`artifacts/ir-lab-mirage-debug.apk`. TFLite MIRAGE khoảng 40,7 MB; BaryIR khoảng
216,2 MB và đã đạt 3 mẫu đối chiếu PyTorch/TFLite.
Ngày 21/11/2026 đã cài và thử trên Samsung Galaxy A31 SM-A315G, Android 12 qua
ADB Wi-Fi. Cả MIRAGE và BaryIR đều PASS so với golden output PyTorch. Lượt thử
CPU 4 luồng, 128×128, app đang hiển thị: MIRAGE trung bình 3,88 giây/ảnh; BaryIR
15,19 giây/ảnh. Mỗi kết quả gồm 1 warmup + 3 lượt đo trên một ảnh kiểm tra tổng hợp.

Đã chuẩn bị [bản phát hành GitHub v0.1.1-demo](https://github.com/phuclhAi/Project-III/releases/tag/v0.1.1-demo)
gồm APK đầy đủ 2 mô hình và báo cáo A31. Bản v0.1.0-demo giữ APK MIRAGE nhẹ và các file TFLite riêng. Repo riêng tư,
cần đăng nhập tài khoản GitHub có quyền truy cập để tải. Trạng thái vẫn là bản
thử 2/10, chưa hoàn thành toàn bộ danh sách thầy yêu cầu.

## 1. Kết nối điện thoại thật

Ứng dụng thử yêu cầu Android 8.0 trở lên. Có thể kết nối qua Wi-Fi trên Android
11 trở lên, như Galaxy A31 Android 12 đã thử:

1. Điện thoại và máy tính dùng cùng Wi-Fi.
2. Bật tùy chọn nhà phát triển, mở **Gỡ lỗi không dây**.
3. Mở **Ghép đôi thiết bị bằng mã ghép nối**; giữ hộp thoại mở.
4. Dùng IP:cổng ở hộp thoại để ghép đôi, nhập mã khi ADB hỏi. Sau đó dùng
   IP:cổng ở màn hình chính Gỡ lỗi không dây để kết nối; hai cổng có thể khác nhau.

```powershell
cd D:\2026.1\Project3
$env:ANDROID_USER_HOME = Join-Path (Get-Location) '.tools\android-user'
$phoneAdb = '.\.tools\android-sdk\platform-tools\adb.exe'
& $phoneAdb pair IP:PAIR_PORT
& $phoneAdb connect IP:CONNECT_PORT
& $phoneAdb devices -l
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\install_android.ps1 -Serial IP:CONNECT_PORT -SmokeTest
```

Thay các IP:cổng bằng giá trị trên điện thoại. Nếu ADB hiển thị cùng điện thoại
qua cả IP và mDNS, dùng `-Serial` để chọn một kết nối cụ thể.

Với cáp USB, trên điện thoại:

1. Mở **Cài đặt → Giới thiệu điện thoại → Số bản dựng**, chạm 7 lần để bật
   tùy chọn nhà phát triển (tên mục có thể khác theo hãng).
2. Mở **Tùy chọn nhà phát triển → Gỡ lỗi USB / USB debugging**.
3. Cắm cáp USB có truyền dữ liệu, mở khóa màn hình.
4. Chấp nhận hộp thoại **Cho phép gỡ lỗi USB từ máy tính này**.

Trên PowerShell của máy tính này:

```powershell
cd D:\2026.1\Project3
& .\.tools\android-sdk\platform-tools\adb.exe devices -l
```

Cần thấy một dòng có serial và trạng thái `device`. Nếu là `unauthorized`,
chấp nhận hộp thoại trên điện thoại rồi chạy lại. Nếu danh sách rỗng, kiểm tra
cáp/cổng, chế độ USB và driver ADB của hãng. Hướng dẫn chính thức:
[kết nối thiết bị Android](https://developer.android.com/studio/run/device).

## 2. Cài APK và kiểm tra số trên điện thoại

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\install_android.ps1 -SmokeTest
```

Script cài `artifacts/ir-lab-debug.apk`, mở **Khôi phục ảnh · IR Lab**, tạo một
ảnh RGB xác định trước rồi chạy mô hình. Nếu APK có golden output đi kèm,
ứng dụng so kết quả điện thoại với kết quả **PyTorch** đã lưu. Xem `Golden MAE`,
`max` và `PASS/FAIL` trên màn hình. Không có golden thì ứng dụng nói rõ chưa
đối chiếu số. `INFERENCE_OK` trong log chỉ chứng minh chạy xong; phải kiểm tra
dòng `PARITY` riêng để kết luận sai lệch đạt ngưỡng.

Nếu đang cắm nhiều máy, thêm `-Serial SERIAL_CUA_MAY`. Có thể chọn mô hình:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\install_android.ps1 -SmokeTest -Model mirage_small_5d_128_fp32.tflite
```

Ứng dụng không cần máy chủ hay quyền Internet. Hai mô hình đã thử trên A31;
số đo và sai lệch có trong `research/reports/galaxy-a31-android12.json`.
App v0.1.1 giữ màn hình sáng trong lúc chạy rồi trả về trạng thái bình thường.
CSV giữ cả lượt MIRAGE ban đầu khi máy được phát hiện đang ngủ; bảng so sánh
dùng hai lượt sau khi app hiển thị trên màn hình.

Để thu CSV và log của riêng IR Lab từ máy đang kết nối:

```powershell
python tools/collect_android_results.py --serial IP:CONNECT_PORT --label galaxy-a31
```

## 3. Chọn ảnh thật và lưu số đo

Trong IR Lab, chọn mô hình → **Chọn ảnh để thử** → **Khôi phục và đo thời gian**.
Ứng dụng hiển thị ảnh vào và kết quả, cho lưu PNG và xuất CSV. Dùng PNG/JPG
đã xoay đúng chiều khi kiểm tra; bản thử chưa xử lý riêng EXIF orientation.

Giao diện mô hình hiện tại là RGB `[0,1]`, float32, NHWC `[1,128,128,3]`.
Ứng dụng **cắt vùng vuông ở giữa rồi thu về 128×128**, không khôi phục toàn ảnh
12 MP. Đo trên CPU với 4 luồng, 1 lượt warmup và 3 lượt tính giờ. Số ms chỉ
bao gồm lời gọi suy luận, không gồm chọn ảnh, đọc model, crop hay lưu PNG.
PSS là bộ nhớ **toàn ứng dụng**. Đây là phép đo triển khai ban đầu; tăng số
lần chạy và dùng cùng ảnh/cấu hình khi làm bảng so sánh chính thức.

Xem log trên máy tính:

```powershell
& .\.tools\android-sdk\platform-tools\adb.exe logcat -s IRLab:I
```

Không dùng ảnh đầu ra của một AI khác làm ground truth. Để đánh giá chất lượng,
cần ảnh suy giảm và ảnh sạch tương ứng, preprocessing giống nhau, rồi tính
PSNR/SSIM trên các tập đúng với paper. Ba ảnh tổng hợp trong bước chuyển đổi
chỉ kiểm tra sai lệch giữa hai runtime.

## 4. Tự chuyển lại bằng Colab

Mở [Google Colab](https://colab.research.google.com/), chọn **Upload notebook**,
mở `colab/MIRAGE_to_TFLite.ipynb`. Chạy lần lượt các ô và tải lên
`artifacts/colab-input.zip` khi ô đầu yêu cầu. Bundle nhỏ này chứa script và
source đã chốt, không chứa checkpoint lớn.

Notebook tạo Python 3.11 riêng, tải checkpoint MIRAGE Small 5D từ Drive của
tác giả, chuyển trên **CPU**, kiểm tra kết quả rồi cho tải `MIRAGE_TFLite.zip`.
Giải nén, chép `.tflite` sang thư mục Download của điện thoại và bấm **Nhập mô
hình .tflite** trong IR Lab. Không phải build lại APK khi nhập file. File import
được đặt tên theo SHA256; golden đối chiếu tự động chỉ có với model được đóng
gói cùng APK, còn model import có thể thử ảnh và đo thời gian.

GPU không bắt buộc cho quy trình này. Keras cũng không bắt buộc: script dùng
[LiteRT Torch của Google](https://github.com/google-ai-edge/litert-torch) để
chuyển từ module PyTorch. Có GPU không tự giải quyết được toán tử không hỗ trợ.

## 5. Chạy lại trên máy tính đã chuẩn bị

Môi trường chuyển đổi nhanh được đặt trong `/var/tmp/project3-ir-convert-20261118`
của Ubuntu WSL, trên filesystem Linux và giữ lại qua các lần khởi động WSL.
Trọng số và kết quả vẫn nằm trong dự án. Có thể chuẩn bị lại môi trường bằng
script đầu dưới đây hoặc dùng Colab ở bước 4.

```powershell
wsl -d Ubuntu --exec sh /mnt/d/2026.1/Project3/tools/setup_conversion_linux.sh
wsl -d Ubuntu --cd /mnt/d/2026.1/Project3 --exec /var/tmp/project3-ir-convert-20261118/env/bin/python tools/export_mirage.py --variant small --size 128 --bundle-android
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\build_android.ps1
```

Chỉ khi ba kiểm tra sai lệch đạt `max_abs_error ≤ 0,002` và `MAE ≤ 0,0005`,
script mới chép model và golden vào `android/app/src/main/assets/models/`.
Kiểm tra trạng thái `converted_and_parity_passed` trong JSON của model ở
`artifacts/`. Trạng thái `pytorch_validated_only` chưa phải chuyển TFLite xong;
`failed` có lỗi và log tương ứng để điều tra.

Để thử Tiny, tải đúng checkpoint và đổi `--variant tiny`. Tiny và Small là
hai biến thể MIRAGE, không được tính thành hai trong mười mô hình thầy yêu cầu.
Muốn tăng 256×256 cần xuất lại, đối chiếu lại và đo lại; app chỉ nhận kích thước
cố định hình vuông tối đa 512 trong bản thử này.

## 6. Mở và sửa ứng dụng

Mở thư mục `android/` bằng Android Studio, hoặc dùng script build ở trên.
Mã ứng dụng ở `android/app/src/main/java/vn/edu/ir/lab/MainActivity.java`.
SDK, Gradle và cache được giữ trong `.tools/`, không sửa PATH hệ thống.
Build đã dùng Java 22, Gradle 8.10.2, AGP 8.7.3, SDK 35, LiteRT 2.1.6.
Mã runtime chuyển đổi được khóa theo phiên bản thực tế trong
`artifacts/requirements-conversion-lock.txt`.

Kiểm tra build: Gradle assemble thành công; báo cáo lint ghi 0 lỗi, 3 cảnh báo.
Log lint còn có chẩn đoán metadata Kotlin 2.3 của thư viện LiteRT do lint đi
kèm AGP 8.7 đọc bằng Kotlin 2.0; ứng dụng viết Java và bước compile/package đã
thành công. Cần kiểm tra runtime trên điện thoại trước khi kết luận tương thích
thiết bị. Chữ ký APK đã xác minh bằng `apksigner`; SHA256 model trong APK khớp
model đã dùng để đối chiếu số. Notebook được kiểm tra cú pháp; quy trình chuyển
đã chạy trên Ubuntu WSL, chưa thực thi notebook trực tiếp trên dịch vụ Colab.

Build lại bộ công cụ nếu cần:

```powershell
python tools/bootstrap_android.py
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\setup_android.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\build_android.ps1
```

Script setup tự chấp nhận các giấy phép Android SDK để cài SDK phục vụ build.
APK dùng chữ ký debug và dành cho thử nghiệm trên máy của bạn.

## 7. Mẫu yêu cầu AI hỗ trợ các mô hình tiếp theo

```text
Đây là repo chính thức ..., commit ..., checkpoint ..., paper ...,
setting cần tái lập là 5-task trong Bảng III của survey.
Hãy kiểm tra kiến trúc và nạp strict trọng số; không xuất model random.
Xác định RGB/BGR, normalization, layout, padding, input phụ và output.
Thử LiteRT Torch trên CPU ở batch=1, kích thước cố định 128x128, FP32.
Nếu có custom op/FFT/routing, chỉ ra node và traceback cụ thể; không tự
thay đổi forward làm khác mô hình. Nếu dùng prompt cố định, ghi rõ đó là
chế độ giới hạn và đối chiếu với pipeline gốc có cùng prompt.
So đầu ra PyTorch và TFLite trên nhiều ảnh, lưu MAE/max error và provenance.
Chỉ đóng gói Android sau khi đối chiếu số đạt. Sau đó đo trên điện thoại thật.
Nếu không có code hoặc đúng checkpoint, ghi rõ thiếu gì, không đoán trọng số.
```

Để chuyển lại BaryIR, khôi phục source và tải checkpoint theo `research/MODELS.md`,
sau đó chạy:

```powershell
python tools/fetch_sources.py --models BaryIR
wsl -d Ubuntu --cd /mnt/d/2026.1/Project3 --exec /var/tmp/project3-ir-convert-20261118/env/bin/python tools/export_baryir.py --bundle-android
```

Script nạp các lớp đã kiểm tra bằng allowlist, giữ `weights_only=True`, nạp strict
và chỉ đóng gói nếu 3 phép đối chiếu đạt. Với bản clone mới, source chỉ kèm binary
MIRAGE; BaryIR phải chuyển lại hoặc lấy model/APK từ bản phát hành khi có.

DFPIR cần
đường embedding CLIP; DSwinIR cần xử lý thư viện custom và checkpoint đúng
setting; các nguồn còn thiếu/không truy cập được ghi trong `research/MODELS.md`.
