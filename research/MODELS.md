# Kiểm tra 10 mô hình trong Bảng III

Đối chiếu ngày 18/11/2026 với PDF trong dự án: *A Survey on All-in-One Image
Restoration: Taxonomy, Evaluation and Future Trends*, 20 trang. Bảng III ở trang
12 đánh giá 5 tác vụ: dehazing, deraining, denoising (σ=25), deblurring và low-light.
Các số trích dẫn bên dưới lấy từ đúng PDF này. Repo hiện tại có thể đã đổi tên,
kiến trúc hoặc cấu hình so với bản 2025; cần giữ commit/checkpoint cho báo cáo.

| Mô hình | Nguồn tác giả | Trọng số đã xác minh | Tình trạng / việc cần làm |
|---|---|---|---|
| RamIR [241] | [Bài gốc, Applied Intelligence](https://link.springer.com/article/10.1007/s10489-024-06226-y) | Chưa tìm thấy liên kết công khai | Chưa tìm thấy repo chính thức từ bài, survey và tìm theo tên/tác giả. Cần tác giả/thầy cung cấp repo/checkpoint; chưa thể chuyển. Mamba thường cần kiểm tra selective scan, nhưng chưa có code RamIR để kết luận toán tử cụ thể. |
| D³Net [248] | [Bài gốc arXiv:2502.19068](https://arxiv.org/abs/2502.19068) | Chưa tìm thấy liên kết công khai | Chưa tìm thấy repo chính thức. Tránh các D3Net về âm thanh, depth hoặc saliency có tên giống nhau. Chưa thể chuyển. |
| Cat-AIR [206] | [GitHub/trang dự án](https://github.com/kongwanbianjinyu/Cat-AIR), [demo tác giả](https://huggingface.co/spaces/jiachenjiang/Cat-AIR/tree/main) | Đã tải checkpoint EMA của demo, 535.261.296 byte | Nạp strict và chạy PyTorch thành công (33.300.711 tham số). `torch.export` bị `GuardOnDataDependentSymNode` tại dòng 310: số cửa sổ giữ lại phụ thuộc nội dung ảnh. Cần xử lý routing động; không dùng trace cố định theo một ảnh. Chưa xác nhận checkpoint demo trùng cấu hình 5 tác vụ Bảng III. |
| DSwinIR [242] | [Aitical/DSwinIR](https://github.com/Aitical/DSwinIR) | Đã tải checkpoint **single-task Rain100L**, 180.648.094 byte | README có kết quả 3 tác vụ và weather, nhưng liên kết pretrained rõ ràng hiện là single-task. Không được dùng bản Rain100L để tuyên bố kết quả 5 tác vụ. Code phụ thuộc `natten` và `basicsr.archs.arch_util` còn thiếu trong snapshot; cần bổ sung và xử lý attention/grid sampling trước export. |
| AnyIR [243] | [Amazingren/AnyIR](https://github.com/Amazingren/AnyIR) | Chưa tìm thấy checkpoint phát hành | README vẫn để `Ckpts release` chưa hoàn thành; [tác giả xác nhận ở issue #5](https://github.com/Amazingren/AnyIR/issues/5#issuecomment-3954227786) rằng bản model release mới là code, checkpoint chưa phát hành; issue #8/#9 tiếp tục xin trọng số. Code có `rfft2/irfft2`. Bản [243] khác AnyIR [233] năm 2024 trong cùng bảng. |
| MIRAGE [244] | [Amazingren/MIRAGE](https://github.com/Amazingren/MIRAGE) | Đã tải **Small 5D** và **Tiny 5D**, có SHA256 | Ứng viên thử đầu tiên. Small nạp strict thành công: 9.678.983 tham số. Script `tools/export_mirage.py` xuất NHWC FP32 và chỉ đưa vào assets Android khi kiểm tra sai lệch đạt ngưỡng. Xem JSON trong artifacts để biết kết quả thực tế. |
| BaryIR [245] | [xl-tang3/BaryIR](https://github.com/xl-tang3/BaryIR) | Đã tải `model_allBaryNet__61_1.0_5D.pt`, 691.290.043 byte | Đã chuyển TFLite FP32 128×128: 53.765.070 tham số; cả 3 mẫu so PyTorch đạt, max error ≤ 1,38e-6. Script dùng allowlist lớp đã kiểm tra và `weights_only=True`, nạp strict. Model và golden output có trong APK đầy đủ; chưa chạy trên điện thoại thật. |
| VLU-Net [153] | [xianggkl/VLU-Net](https://github.com/xianggkl/VLU-Net) | Tác giả cung cấp archive `.7z` khoảng **6,55 GB** | Dừng tải gói đầy đủ trên ổ D để dành dung lượng cho chuyển đổi/build. Phần tải dở đã xóa. Link tải nằm trong README; phù hợp tải/giải nén ở Colab còn nhiều dung lượng. `Final.forward` cần ảnh và vector degradation; phải giữ đường tạo vector từ CLIP hoặc khai báo rõ chế độ dùng prompt cố định. Chưa chuyển TFLite. |
| DFPIR [247] | [TxpHome/DFPIR](https://github.com/TxpHome/DFPIR) | Đã tải 3D, 3D-SP và 5D `.pth.tar` | Nạp đọc checkpoint với `weights_only=True` thành công. `forward(image, text_code)` cần embedding CLIP; code dùng top-k/shuffle/mask. Cần export cả đường cung cấp embedding hoặc các prompt cố định đã xác minh; app một đầu vào hiện chưa chạy trực tiếp mô hình này. |
| CyclicPrompt [152] | [RongxinL/CyclicPrompt](https://github.com/RongxinL/CyclicPrompt) | Link Drive chính thức trả **HTTP 404** trong lần kiểm tra này | Đã tải source; gdown cũng không truy cập được checkpoint. [Issue #6](https://github.com/RongxinL/CyclicPrompt/issues/6) cũng báo hỏng link, chưa có phản hồi. Cần link cập nhật từ tác giả. Cấu hình public là weather; cần xác minh trọng số đúng 5 tác vụ trong Bảng III. |

Mã nguồn tải trong `third_party/`; commit được ghi ở `source-lock.json`.
Đường dẫn, dung lượng và SHA256 các file tải thành công có trong
`weight-downloads.json`. Cat-AIR có bản ghi riêng tại
`upstream/cat-air-checkpoint.json`. File tải được không đồng nghĩa đã chuyển đổi
hoặc chạy được trên điện thoại.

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
