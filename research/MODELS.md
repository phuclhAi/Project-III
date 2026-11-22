# Kiểm tra 10 mô hình trong Bảng III

Đối chiếu ngày 18/11/2026, cập nhật triển khai ngày 22/11/2026 với PDF trong dự án: *A Survey on All-in-One Image
Restoration: Taxonomy, Evaluation and Future Trends*, 20 trang. Bảng III ở trang
12 đánh giá 5 tác vụ: dehazing, deraining, denoising (σ=25), deblurring và low-light.
Các số trích dẫn bên dưới lấy từ đúng PDF này. Repo hiện tại có thể đã đổi tên,
kiến trúc hoặc cấu hình so với bản 2025; cần giữ commit/checkpoint cho báo cáo.

| Mô hình | Nguồn tác giả | Trọng số đã xác minh | Tình trạng / việc cần làm |
|---|---|---|---|
| RamIR [241] | [Bài gốc, Applied Intelligence](https://link.springer.com/article/10.1007/s10489-024-06226-y) | Chưa tìm thấy liên kết công khai | Chưa tìm thấy repo chính thức từ bài, survey và tìm theo tên/tác giả. Cần tác giả/thầy cung cấp repo/checkpoint; chưa thể chuyển. Mamba thường cần kiểm tra selective scan, nhưng chưa có code RamIR để kết luận toán tử cụ thể. |
| D³Net [248] | [Bài gốc arXiv:2502.19068](https://arxiv.org/abs/2502.19068), [repo cùng tên bài](https://github.com/MingC715/D3Net) | Repo có code nhưng chưa có checkpoint | Kiểm tra lại ngày 21/11 tìm thấy repo `MingC715/D3Net`, commit `87a8c2b950578d710628d47b42e7c55379f19c15`; nguồn cũ `codeshop715/D3Net` chuyển hướng về đây. Thư mục `ckpt` chỉ có README, không có trọng số/release. README dẫn nguồn `Anonymous0515/D3Net` hiện trả 404; chưa xác minh độc lập chủ repo là tác giả paper. Không dùng D3Net âm thanh/HSI hoặc checkpoint tự huấn luyện cho tác vụ khác để thay thế. |
| Cat-AIR [206] | [GitHub/trang dự án](https://github.com/kongwanbianjinyu/Cat-AIR), [demo tác giả](https://huggingface.co/spaces/jiachenjiang/Cat-AIR/tree/main) | Đã tải checkpoint EMA của demo, 535.261.296 byte | **Đã cài/chạy thử TFLite trên A31 nhưng FAIL đối chiếu**, chưa tính là hoàn tất. Bản PyTorch điều chỉnh đã khớp 3/3 mẫu, kể cả zero; TFLite gốc vướng `STABLEHLO_SORT`. Bản đổi sang `TOPK_V2` chạy được nhưng chọn khác một số cửa sổ: PC cả 3 mẫu tổng hợp và 5 ảnh tác giả đều vượt ngưỡng ở cả 2 backend. A31 khoảng **23,62 giây/ảnh**, max golden **0,0111896**, MAE **0,0006605**. Gói UNVERIFIED được ẩn khỏi danh sách thường sau phép thử. Xem `reports/catair-galaxy-a31-diagnostic.json`. Chưa xác nhận checkpoint demo trùng setting Bảng III. |
| DSwinIR [242] | [Aitical/DSwinIR](https://github.com/Aitical/DSwinIR) | Đã tải checkpoint **single-task Rain100L**, 180.648.094 byte | **PASS trên A31 bản Rain100L**, khoảng **40,36 giây/ảnh 128×128**, CPU 4 luồng; max golden error **0,0000033**. Nạp strict 22.481.868 tham số. NATTEN 0.17.1 chính thức, toán tử và cả mạng trước/sau viết lại đã đối chiếu; padding reflect bội số 16 đạt so ảnh tác giả. TFLite PASS 3/3 mẫu trên PC, 365.125.428 byte; gói ZIP 90.746.626 byte. Các link Results là ảnh PNG, không phải trọng số 5D. Bản Rain100L chỉ khử mưa, không thay thế setting 5 tác vụ Bảng III. Xem `reports/dswinir-galaxy-a31.json`. |
| AnyIR [243] | [Amazingren/AnyIR](https://github.com/Amazingren/AnyIR) | Chưa tìm thấy checkpoint phát hành | README vẫn để `Ckpts release` chưa hoàn thành; [tác giả xác nhận ở issue #5](https://github.com/Amazingren/AnyIR/issues/5#issuecomment-3954227786) rằng bản model release mới là code, checkpoint chưa phát hành; issue #8/#9 tiếp tục xin trọng số. Code có `rfft2/irfft2`. Bản [243] khác AnyIR [233] năm 2024 trong cùng bảng. |
| MIRAGE [244] | [Amazingren/MIRAGE](https://github.com/Amazingren/MIRAGE) | Đã tải **Small 5D** và **Tiny 5D**, có SHA256 | Small nạp strict thành công: 9.678.983 tham số. TFLite FP32 đã PASS trên Galaxy A31 SM-A315G, Android 12: khoảng 4,15 giây/ảnh 128×128, CPU 4 luồng; max error golden khoảng 0,7e-6. Tiny mới tải trọng số. |
| BaryIR [245] | [xl-tang3/BaryIR](https://github.com/xl-tang3/BaryIR) | Đã tải `model_allBaryNet__61_1.0_5D.pt`, 691.290.043 byte | TFLite FP32 128×128: 53.765.070 tham số, cả 3 mẫu so PyTorch trên PC đạt. Đã PASS trên Galaxy A31 Android 12: khoảng 13,47 giây/ảnh, CPU 4 luồng; max error golden khoảng 2,2e-6. Script giữ `weights_only=True` với allowlist và nạp strict. |
| VLU-Net [153] | [xianggkl/VLU-Net](https://github.com/xianggkl/VLU-Net) | Đã tải archive **6.548.860.079 byte** và xác minh checkpoint `5task_vlunet.ckpt` | **PASS trên A31 Android 12**: khoảng 12,39 giây/ảnh 128×128, max golden error 0,7e-6. TFLite FP32 498.385.412 byte giữ toàn bộ OpenCLIP theo ảnh + adapter + VLUNet(7); cả 3 mẫu so với forward gốc đạt. Bicubic antialias dùng ma trận hệ số lấy từ chính PyTorch, đã kiểm tra tiền xử lý và toàn mạng. |
| DFPIR [247] | [TxpHome/DFPIR](https://github.com/TxpHome/DFPIR) | Đã tải 3D, 3D-SP và **5D**, nạp strict bản 5D | **PASS đủ 7/7 prompt trên A31**, CPU builtin 4 luồng, khoảng 11,8 giây/ảnh; max golden error lớn nhất 2,51e-5. TFLite FP32 126.558.752 byte đạt 21/21 mẫu trên PC ở cả XNNPACK và builtin cho đúng 7 prompt CLIP, embedding không L2-normalize. Gói tự chọn builtin vì XNNPACK trên A31 lệch ở σ50; lỗi và cách sửa đều được giữ trong báo cáo. |
| CyclicPrompt [152] | [RongxinL/CyclicPrompt](https://github.com/RongxinL/CyclicPrompt) | Link Drive chính thức trả **HTTP 404**, kiểm tra lại ngày 21/11 | Đã kiểm tra cả trang xem Drive và đường tải trực tiếp; đều 404. [Issue #6](https://github.com/RongxinL/CyclicPrompt/issues/6) báo hỏng link, chưa có phản hồi. Fork công khai không bổ sung trọng số. Cần link cập nhật; README có dataset 5 tác vụ nhưng các YAML public là all-weather, nên khi có checkpoint vẫn phải xác minh setting trước khi báo kết quả Bảng III. |

Mã nguồn tải trong `third_party/`; commit được ghi ở `source-lock.json`.
Đường dẫn, dung lượng và SHA256 các file tải thành công có trong
`weight-downloads.json`. Cat-AIR có bản ghi riêng tại
`upstream/cat-air-checkpoint.json`. File tải được không đồng nghĩa đã chuyển đổi
hoặc chạy được trên điện thoại.

## Các mô hình này làm gì?

Đây là các mạng **khôi phục ảnh**: nhận ảnh bị suy giảm và dự đoán ảnh rõ hơn.
Năm tác vụ trong bảng là khử sương, khử vệt mưa, khử nhiễu, giảm nhòe và tăng
sáng cho ảnh thiếu sáng. Mỗi phương pháp học cách nhận biết và xử lý suy giảm
khác nhau; không phải chatbot. Khả năng thực tế còn phụ thuộc checkpoint đã
huấn luyện: bản DSwinIR Rain100L chỉ là bản khử mưa, không đại diện cho cả năm tác vụ.

File `.pth/.pt/.ckpt` lưu trọng số đã học, cần đúng kiến trúc và cấu hình để chạy.
File `.tflite` chứa đồ thị suy luận cùng trọng số để ứng dụng Android gọi qua
runtime LiteRT/TFLite. Điện thoại cài APK IR Lab rồi nhập gói mô hình; không cài
trực tiếp file `.pth` như một ứng dụng. Việc chạy ra ảnh chỉ xác nhận chương trình
thực thi được; đối chiếu số và đánh giá chất lượng ảnh là các bước kiểm tra tiếp theo.

## Cách kiểm tra một mô hình trước khi ghi “chạy được Android”

1. Ghi đúng paper, commit, checkpoint và setting (3D/5D/single/weather).
2. Khởi tạo kiến trúc chính xác, nạp strict state_dict, `.eval()` và chạy PyTorch.
3. Ghi giao diện: RGB/BGR, chuẩn hóa, NCHW/NHWC, padding, prompt phụ, đầu ra.
4. Xuất FP32 với kích thước cố định nhỏ; giữ forward đúng, không thay toán tử
   bằng phép xấp xỉ rồi báo là bản gốc.
5. So sánh PyTorch/TFLite trên nhiều ảnh. Ba mẫu tổng hợp trong script là kiểm
   tra triển khai ban đầu, chưa thay cho PSNR/SSIM trên benchmark.
6. Cài APK thật, chạy golden input để so số trên điện thoại, rồi thử ảnh thật.
7. Đo thời gian sau warmup, cùng kích thước, số luồng và chế độ CPU/GPU. Ghi
   riêng ảnh crop/tile và ảnh nguyên kích thước; không suy diễn từ 128×128 ra ảnh 12 MP.
8. Sau khi FP32 đúng mới thử FP16/INT8. INT8 cần dữ liệu đại diện và kiểm tra
   chất lượng lại; file nhỏ hơn không đảm bảo nhanh hơn trên mọi điện thoại.

## Tại sao không chỉ đổi đuôi .pth thành .tflite?

`.pth/.pt/.ckpt` có thể chỉ chứa trọng số, hoặc còn chứa optimizer và lớp Python.
LiteRT cần đồ thị suy luận cụ thể. Keras là một thư viện, Colab là môi trường
chạy; GPU không bắt buộc cho phần lớn quá trình chuyển đồ thị. Công cụ đang
dùng là [LiteRT Torch chính thức](https://github.com/google-ai-edge/litert-torch),
có thể xuất trực tiếp từ PyTorch. ONNX → TensorFlow → TFLite là một đường khác,
nhưng vẫn phải xử lý các toán tử và đối chiếu số, không bảo đảm giải quyết được
Mamba, custom attention, routing hay FFT.
