# Thử mô hình khôi phục ảnh trên điện thoại Android

Đã đọc PDF trong dự án và đối chiếu đúng 10 mô hình thầy chọn ở Bảng III,
trang 12. Xem [bảng kiểm tra từng mô hình](research/MODELS.md) để biết nguồn,
checkpoint, cấu hình và việc còn vướng. Mô hình thử đầu tiên là **MIRAGE Small
5 tác vụ**, dùng checkpoint chính thức, không huấn luyện lại.

Kết quả hiện có: **4 bản đủ 5 tác vụ đã chuyển TFLite và PASS trên Galaxy A31**:
MIRAGE Small 5D, BaryIR 5D, DFPIR 5D và VLU-Net 5D. DFPIR đã đạt đủ 7/7 prompt
trên điện thoại; VLU-Net chạy đầy đủ nhánh CLIP theo ảnh và mạng khôi phục.
Checkpoint của 6 họ mô hình đã tải được, trong đó DSwinIR mới có bản single-task.
DSwinIR Rain100L đã chuyển TFLite, đạt 3/3 mẫu so PyTorch trên PC và **PASS trên
A31**, khoảng **40,36 giây/ảnh 128×128**, max error 0,0000033. Gói nhập khoảng
90,7 MB. Bản này chỉ khử mưa, không thay thế bản
5 tác vụ thầy yêu cầu. Cat-AIR đã chạy thử trên A31 khoảng 23,6 giây/ảnh nhưng
FAIL đối chiếu số; gói UNVERIFIED đã được ẩn khỏi danh sách dùng thường.
Gói DSwinIR và báo cáo PC có ở [v0.2.1-rain-preview](https://github.com/phuclhAi/Project-III/releases/tag/v0.2.1-rain-preview).
MIRAGE đã đạt 3 mẫu tổng hợp và 1 ảnh mờ sương trong đối chiếu PyTorch/TFLite.
APK đầy đủ 2 mô hình khoảng 287,3 MB; APK MIRAGE nhẹ khoảng 70,8 MB ở
`artifacts/ir-lab-mirage-debug.apk`. TFLite MIRAGE khoảng 40,7 MB; BaryIR khoảng
216,2 MB và đã đạt 3 mẫu đối chiếu PyTorch/TFLite.
Ngày 21/11/2026 đã cài và thử trên Samsung Galaxy A31 SM-A315G, Android 12 qua
ADB Wi-Fi. Cả bốn mô hình đều PASS so với golden output PyTorch. Lượt thử
CPU 4 luồng, 128×128, app đang hiển thị: MIRAGE trung bình 4,15 giây/ảnh; BaryIR
13,47 giây/ảnh. Mỗi kết quả gồm 1 warmup + 3 lượt đo trên một ảnh kiểm tra tổng hợp.

Đã chuẩn bị [bản GitHub v0.2.0-preview](https://github.com/phuclhAi/Project-III/releases/tag/v0.2.0-preview)
gồm APK có sẵn MIRAGE + BaryIR, gói DFPIR khoảng 117 MB và gói VLU-Net khoảng
462 MB để nhập riêng. VLU-Net giữ đầy đủ CLIP theo ảnh; TFLite khoảng 498 MB.
DFPIR giữ đúng 7 mô tả tác vụ của tác giả; CLIP text embedding được tính trước
và không L2-normalize. Không hỗ trợ nhập câu mô tả tùy ý trong chế độ này.
Repo riêng tư,
cần đăng nhập tài khoản GitHub có quyền truy cập để tải. Trạng thái vẫn là bản
thử đang hoàn thiện, chưa hoàn thành toàn bộ danh sách thầy yêu cầu.

DFPIR đạt 21 mẫu trên PC cho cả XNNPACK và builtin. Trên A31, XNNPACK lệch ở
σ50; đổi sang CPU builtin thì đủ **7/7 prompt đạt**, không đổi trọng số.
Gói tự đặt builtin mặc định cho DFPIR. VLU-Net đạt khoảng 12,4 giây/ảnh 128×128;
DFPIR khoảng 11,8 giây/ảnh. Báo cáo chi tiết và CSV ở
`research/reports/galaxy-a31-v020.json` và `galaxy-a31-v020-benchmark.csv`.

Để cài **không cần USB hoặc ADB**: đăng nhập GitHub trên điện thoại, tải APK và
hai file `.model.zip` từ bản phát hành, cài APK, rồi trong IR Lab bấm **Nhập mô
hình .tflite hoặc gói .model.zip** và chọn từng ZIP ở Download. Giữ nguyên ZIP;
app tự kiểm tra SHA256 và nhập model, prompt, golden. Với DFPIR, chọn thêm tác
vụ ở danh sách bên dưới tên mô hình trước khi chọn ảnh và bấm Khôi phục.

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

Ứng dụng không cần máy chủ hay quyền Internet. Bốn bản 5D đã thử trên A31;
số đo và sai lệch có trong `research/reports/galaxy-a31-v020.json`. Bản DSwinIR
chỉ khử mưa có báo cáo riêng ở `research/reports/dswinir-galaxy-a31.json`.
App giữ màn hình sáng trong lúc chạy rồi trả về trạng thái bình thường.
CSV giữ cả lượt MIRAGE ban đầu khi máy đang ngủ và lượt DFPIR XNNPACK bị lệch.
Báo cáo mới chọn các lượt cuối đã PASS trên APK 0.2.0, gồm đủ 7 prompt DFPIR.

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
được đặt tên theo SHA256. File `.tflite` nhập riêng chỉ cho thử ảnh và đo thời
gian; gói `.model.zip` nhập cả golden và metadata để kiểm tra số bằng ADB.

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

Để tái lập thêm DFPIR và VLU-Net trên môi trường Linux đã chuẩn bị:

```powershell
python -m pip install --target .tools/python gdown==5.2.0
python tools/fetch_sources.py --models DFPIR VLU-Net
python tools/download_weights.py dfpir
python tools/prepare_clip.py
python tools/download_vlunet_archive.py --remove-archive
wsl -d Ubuntu --exec sh /mnt/d/2026.1/Project3/tools/setup_conversion_linux.sh
wsl -d Ubuntu --cd /mnt/d/2026.1/Project3 --exec /var/tmp/project3-ir-convert-20261118/env/bin/python tools/export_dfpir.py
wsl -d Ubuntu --cd /mnt/d/2026.1/Project3 --exec /var/tmp/project3-ir-convert-20261118/env/bin/python tools/export_vlunet.py
```

Script VLU-Net cần khoảng 8,7 GB trống tạm trên ổ chứa Windows Temp để tải
archive, rồi chỉ giải nén checkpoint 5 tác vụ và adapter. `--remove-archive`
xóa đúng archive đã kiểm tra sau khi xác minh SHA256 các file cần dùng.
Checkpoint 5 tác vụ chứa cả CLIP; không thay bằng CLIP OpenAI đã dùng cho DFPIR.
Hai exporter tạo `.model.zip` trong `artifacts/`. VLU-Net đưa bicubic, chuẩn hóa,
nhánh CLIP theo ảnh và mạng khôi phục vào cùng một đồ thị một đầu vào RGB.
DFPIR dùng hai đầu vào RGB + embedding 512 chiều; app cung cấp đúng embedding
cho prompt đã chọn và dùng backend builtin theo metadata của gói.

Các phép đối chiếu đều dùng ngưỡng max error 0,002 và MAE 0,0005. DFPIR giữ
top-k và routing theo prompt/ảnh; phép index kênh được viết lại bằng
`index_select` tương đương cho batch 1, đã so với forward tác giả trên 21 mẫu.
Thư mục `research/reports/` giữ cả lỗi XNNPACK trên A31 và bản thử Cat-AIR bị
loại, để không nhầm bản đã tải/chạy PyTorch với bản đã chuyển và kiểm tra đạt.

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

## Đánh giá MIRAGE và YOLACT trên COCO val2017

MIRAGE Small 5D là mô hình khôi phục được chọn cho thí nghiệm. YOLACT ResNet50
dự đoán hộp và mask của từng đối tượng. Đo COCO AP trên cùng ID ảnh và bộ nhãn
`instances_val2017.json`. Ảnh nhiễu được tạo ở kích thước gốc bằng nhiễu Gaussian
σ=25 trên thang pixel 0–255. Seed theo ID ảnh giúp tái tạo đúng nhiễu khi chạy lại.

Trên laptop đã chạy đủ 5.000 cặp ảnh với YOLACT ResNet50. AP lấy trung bình theo
các ngưỡng IoU từ 0,50 đến 0,95 và được báo cáo trên thang 0–100.

| Điều kiện trên toàn bộ COCO val2017 | AP hộp | AP mask |
|---|---:|---:|
| Ảnh gốc | 26,92 | 24,72 |
| Ảnh nhiễu Gaussian σ=25 | 20,98 | 18,79 |

Nhiễu làm giảm 5,94 điểm AP hộp và 5,93 điểm AP mask. Lượt toàn tập dùng
PyTorch CUDA FP32 trên laptop. Với cùng checkpoint và hậu xử lý, phép đối
chiếu trên 24 ảnh cho cùng AP giữa CUDA và bản LiteRT của John Rocky.
[Kết quả đủ 5.000 ảnh](research/reports/yolact-coco-val2017-full.json) ·
[Đối chiếu CUDA và LiteRT](research/reports/yolact-coco-cuda-litert-parity-24.json)

MIRAGE chia ảnh thành các ô 128×128, dùng bước 96 pixel và ghép vùng chồng lấp.
Trên cùng 24 ảnh thử, giữ nguyên kích thước khi khôi phục cho kết quả dưới đây.

| Điều kiện trên 24 ảnh | AP hộp | AP mask |
|---|---:|---:|
| Ảnh gốc | 42,14 | 40,98 |
| Nhiễu Gaussian σ=25 | 38,68 | 35,80 |
| Nhiễu rồi qua MIRAGE ở kích thước gốc | 37,42 | 37,42 |

MIRAGE tăng 1,62 điểm AP mask và giảm khoảng 1,26 điểm AP hộp so với ảnh nhiễu.
Đây là kết quả trên mẫu 24 ảnh. Một lượt đối chứng thử thu ảnh về cạnh dài 256,
khôi phục rồi phóng lại. Lượt đó cho AP mask 31,71 với MIRAGE và 30,53 khi chỉ
đổi kích thước. APK dùng quy trình giữ kích thước gốc.
[Kết quả 24 ảnh kích thước gốc](research/reports/yolact-coco-pilot-24-native.json) ·
[Kết quả đối chứng đổi kích thước](research/reports/yolact-coco-pilot-24-resize.json)

Trên laptop đã có môi trường WSL của dự án, tải dữ liệu vào thư mục tạm và cài
`pycocotools==2.0.11`, `opencv-python-headless==4.12.0.88` cho Python benchmark.
Dùng `--with-cuda` nếu muốn tải thêm mã nguồn và cùng checkpoint ResNet50 của tác
giả. Chế độ CUDA yêu cầu môi trường có PyTorch và torchvision tương thích CUDA.
[Nguồn COCO](https://cocodataset.org/#download) ·
[YOLACT LiteRT của John Rocky](https://huggingface.co/litert-community/YOLACT-ResNet50-LiteRT) ·
[Trọng số YOLACT gốc](https://huggingface.co/dbolya/yolact-resnet50)

```powershell
$dataDir = Join-Path $env:TEMP 'project3-yolact-coco2017'
python tools/prepare_yolact_data.py $dataDir
$linuxData = (wsl -d Ubuntu --exec wslpath -a $dataDir).Trim()
$evalPython = '/var/tmp/project3-ir-convert-20261118/env/bin/python'
$repoLinux = '/mnt/d/2026.1/Project3'
wsl -d Ubuntu --cd $repoLinux --exec $evalPython tools/evaluate_yolact.py --data $linuxData --output "$linuxData/full-evaluation"
wsl -d Ubuntu --cd $repoLinux --exec $evalPython tools/evaluate_yolact.py --data $linuxData --output artifacts/yolact-pilot --limit 24 --restore --save-examples 3
wsl -d Ubuntu --cd $repoLinux --exec $evalPython tools/evaluate_yolact.py --data $linuxData --output artifacts/yolact-native-pilot --limit 24 --restore --restore-max-edge 0 --save-examples 3
```

Lượt CPU dùng TFLite của John Rocky. Để chạy GPU, dùng Python có CUDA và thêm
`--backend cuda --decode-workers 2`. Script kiểm tra priors và cả bốn đầu ra thô
của PyTorch so với LiteRT trước khi chấm. Kết quả ghi trong `results.json`; nếu
bị ngắt, chạy lại cùng tham số và thư mục để tiếp tục từ `predictions.sqlite`.
Dùng thư mục đầu ra riêng cho mỗi backend. Để thử khôi phục ở kích thước gốc,
thêm `--restore-max-edge 0` và chọn thư mục đầu ra khác.

Chuẩn bị APK benchmark từ ba ảnh đầu tiên của lượt giữ kích thước gốc và hai
mô hình đã chốt. APK có tên **IR Lab COCO** và cài song song với IR Lab hiện tại.

```powershell
$cocoAssets = Join-Path $dataDir 'android-assets'
python tools/prepare_yolact_android.py --data $dataDir --pilot artifacts/yolact-native-pilot --assets $cocoAssets
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\build_android.ps1 -CocoAssets $cocoAssets
```

Cài `artifacts/ir-lab-coco-debug.apk`. Mở **IR Lab COCO → Đánh giá COCO với YOLACT**,
chạy lần lượt 3 ảnh có sẵn, xem mask và thời gian rồi bấm **Xuất kết quả JSON**.
Chuyển file `yolact-coco-results.json` sang laptop để tính AP với đúng nhãn COCO.
Lấy mốc so trên chính ba ảnh này trong báo cáo `yolact-coco-laptop-reference-for-android.json`.
Laptop dùng OpenCV để resize BGR vào YOLACT. App dùng resize bilinear của Android;
kết quả được chấm riêng trên cùng nhãn và cùng quy tắc hậu xử lý. Bài thử APK trên
máy ảo Android 12 xác nhận một ảnh chạy đủ ba nhánh và xuất được JSON.
[Kiểm tra APK](research/reports/yolact-coco-apk-20261209.json) ·
[Mốc laptop cho 3 ảnh trong APK](research/reports/yolact-coco-laptop-reference-for-android.json)

```powershell
wsl -d Ubuntu --cd $repoLinux --exec $evalPython tools/score_yolact_android.py --annotations "$linuxData/instances_val2017.json" --predictions artifacts/yolact-coco-results.json --output artifacts/yolact-a31-ap.json
```

### Kết quả trên Galaxy A31

Ngày 15/12/2026 đã cài đúng APK ở trên, SHA256 khớp với báo cáo, lên Samsung
Galaxy A31 SM-A315G Android 12 qua ADB Wi-Fi. Mô hình khôi phục duy nhất trong
APK là **MIRAGE Small 5D**. Điện thoại tự tạo ảnh khôi phục rồi đưa cả ba nhánh
vào YOLACT LiteRT. App chạy trên CPU 4 luồng, đủ 3 ảnh COCO 260266, 344795 và
68833. AP được tính trên laptop bằng đúng nhãn `instances_val2017.json`.

| Điều kiện trên 3 ảnh | AP hộp A31 | AP mask A31 | AP hộp laptop | AP mask laptop |
|---|---:|---:|---:|---:|
| Ảnh gốc | 49,83 | 49,56 | 50,21 | 49,54 |
| Nhiễu Gaussian σ=25 | 40,59 | 42,23 | 40,59 | 41,17 |
| Nhiễu rồi qua MIRAGE | 33,05 | 32,95 | 41,46 | 42,67 |

Ảnh gốc và ảnh nhiễu cho AP gần như trùng với laptop. Ở nhánh MIRAGE, nhãn, số
phát hiện và điểm của các phát hiện trên điện thoại cũng khớp với laptop, chỉ
lệch khoảng ±0,01. Toàn bộ chênh lệch AP đến từ ảnh 344795. Ảnh này có 2 đối
tượng thật là lò nướng và bánh kem. Laptop giữ phát hiện bánh kem với điểm 0,0502,
vừa trên ngưỡng 0,05. Trên điện thoại, điểm này xuống dưới 0,05 nên phát hiện bị
loại, AP của lớp bánh kem trên ảnh này từ 100 về 0. Mẫu 3 ảnh quá nhỏ để AP ổn
định. Kết quả này dùng để xác nhận quy trình chạy đúng trên điện thoại, không
dùng để so sánh chất lượng.

Thời gian trung vị trên A31: MIRAGE khôi phục cả ảnh, có cạnh dài 640, theo ô 128×128 mất
khoảng **157 giây/ảnh**, trong khoảng 122–166 giây. YOLACT mất khoảng 13–16 giây
cho mỗi nhánh, tính cả tiền xử lý và hậu xử lý.
[Kết quả Galaxy A31](research/reports/yolact-coco-galaxy-a31.json)
