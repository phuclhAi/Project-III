package vn.edu.ir.lab;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Debug;
import android.util.Log;
import android.view.View;
import android.view.WindowManager;
import android.widget.*;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import java.io.*;
import java.nio.*;
import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "IRLab";
    private static final int PICK_IMAGE = 1, PICK_MODEL = 2, SAVE_IMAGE = 3, SAVE_CSV = 4;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final List<String> models = new ArrayList<>();
    private Spinner modelPicker, taskPicker;
    private ModelFiles modelFiles;
    private TextView status;
    private ImageView before, after;
    private Button runButton, imageButton, modelButton;
    private Bitmap inputImage, resultImage;
    private boolean busy;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        modelFiles = new ModelFiles(this);
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(24, 20, 24, 30);
        page.setBackgroundColor(Color.rgb(245, 247, 250));
        // Respect status/navigation bars, including edge-to-edge enforcement on Android 15.
        page.setOnApplyWindowInsetsListener((v, insets) -> {
            v.setPadding(24, 20 + insets.getSystemWindowInsetTop(), 24, 30 + insets.getSystemWindowInsetBottom());
            return insets;
        });
        TextView title = new TextView(this);
        title.setText("Khôi phục ảnh · IR Lab"); title.setTextSize(25); page.addView(title);
        TextView description = new TextView(this);
        description.setText("Chạy trên điện thoại bằng CPU, 4 luồng. Ảnh thử được cắt vuông ở giữa rồi thu về kích thước mô hình.\nKết quả này dùng để kiểm tra triển khai; chưa thay thế đánh giá trên bộ dữ liệu chuẩn.");
        page.addView(description);
        modelPicker = new Spinner(this); page.addView(modelPicker);
        taskPicker = new Spinner(this); taskPicker.setVisibility(View.GONE); page.addView(taskPicker);
        modelPicker.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(AdapterView<?> parent, View view, int position, long id) { updateTasks(); }
            @Override public void onNothingSelected(AdapterView<?> parent) { taskPicker.setVisibility(View.GONE); }
        });
        modelButton = button(page, "Nhập mô hình .tflite hoặc gói .model.zip", v -> openFile(PICK_MODEL, "*/*"));
        imageButton = button(page, "Chọn ảnh để thử", v -> openFile(PICK_IMAGE, "image/*"));
        runButton = button(page, "Khôi phục và đo thời gian", v -> runSelected(false));
        try {
            if (Arrays.asList(getAssets().list("yolact")).contains("examples.json")) {
                button(page, "Đánh giá COCO với YOLACT", v -> {
                    if (!busy) startActivity(new Intent(this, CocoEvaluationActivity.class));
                });
            }
        } catch (IOException error) { Log.w(TAG, "Cannot list COCO benchmark assets", error); }
        status = new TextView(this); status.setTextIsSelectable(true); page.addView(status);
        before = image(page); after = image(page);
        button(page, "Lưu ảnh kết quả PNG", v -> {
            if (resultImage == null) { show("Hãy chạy mô hình trước."); return; }
            saveAs(SAVE_IMAGE, "image/png", "restored.png");
        });
        button(page, "Xuất kết quả đo CSV", v -> saveAs(SAVE_CSV, "text/csv", "ir-benchmark.csv"));
        ScrollView scroll = new ScrollView(this); scroll.addView(page); setContentView(scroll);
        reloadModels();
        show(Build.MANUFACTURER + " " + Build.MODEL + " · Android " + Build.VERSION.RELEASE + "\nChọn mô hình và ảnh để bắt đầu.");
        if (getIntent().getBooleanExtra("smoke_test", false)) {
            String requested = getIntent().getStringExtra("model");
            if (requested != null && models.contains(requested)) modelPicker.setSelection(models.indexOf(requested));
            runSelected(true);
        }
    }

    private Button button(LinearLayout parent, String label, View.OnClickListener action) {
        Button b = new Button(this); b.setText(label); b.setOnClickListener(action); parent.addView(b); return b;
    }
    private ImageView image(LinearLayout parent) {
        ImageView v = new ImageView(this); v.setAdjustViewBounds(true); v.setMaxHeight(700);
        parent.addView(v, new LinearLayout.LayoutParams(-1, -2)); return v;
    }
    private void show(String message) { status.setText(message); }
    private void openFile(int code, String mime) {
        if (busy) return;
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType(mime).addCategory(Intent.CATEGORY_OPENABLE);
        if (code == PICK_MODEL) intent.putExtra(android.provider.DocumentsContract.EXTRA_INITIAL_URI,
                Uri.parse("content://com.android.externalstorage.documents/document/primary%3ADownload"));
        startActivityForResult(intent, code);
    }
    private void saveAs(int code, String mime, String name) {
        startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).setType(mime)
                .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE, name), code);
    }
    private void reloadModels() {
        models.clear();
        try {
            String[] bundled = getAssets().list("models");
            if (bundled != null) for (String f : bundled) if (f.endsWith(".tflite")) models.add(f);
        } catch (IOException e) { Log.w(TAG, "Cannot list assets", e); }
        File directory = new File(getFilesDir(), "models");
        File[] local = directory.listFiles();
        if (local != null) for (File f : local) {
            if (f.isFile() && f.getName().endsWith(".tflite") && !models.contains(f.getName())) models.add(f.getName());
            if (f.isDirectory() && f.getName().startsWith("pack_")) {
                File[] packed = f.listFiles();
                if (packed != null) for (File p : packed) if (p.isFile() && p.getName().endsWith(".tflite")) models.add(f.getName() + "/" + p.getName());
            }
        }
        Collections.sort(models);
        modelPicker.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, models));
        int initialModel = models.indexOf("mirage_small_5d_128_fp32.tflite");
        if (initialModel >= 0) modelPicker.setSelection(initialModel);
        runButton.setEnabled(!models.isEmpty());
    }
    private void updateTasks() {
        try {
            int index = modelPicker.getSelectedItemPosition();
            ModelFiles.Config config = index < 0 ? null : modelFiles.configuration(models.get(index));
            taskPicker.setVisibility(config == null || !config.hasText ? View.GONE : View.VISIBLE);
            if (config != null && config.hasText) {
                taskPicker.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, config.labels));
                taskPicker.setSelection(Math.min(1, config.labels.length - 1));
            }
        } catch (Exception e) { taskPicker.setVisibility(View.GONE); show("Lỗi metadata: " + e.getMessage()); }
    }
    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (result != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();
        try {
            if (request == PICK_IMAGE) {
                BitmapFactory.Options options = new BitmapFactory.Options(); options.inJustDecodeBounds = true;
                try (InputStream stream = getContentResolver().openInputStream(uri)) { BitmapFactory.decodeStream(stream, null, options); }
                options.inSampleSize = 1;
                while (Math.max(options.outWidth, options.outHeight) / options.inSampleSize > 1536) options.inSampleSize *= 2;
                options.inJustDecodeBounds = false;
                try (InputStream stream = getContentResolver().openInputStream(uri)) { inputImage = BitmapFactory.decodeStream(stream, null, options); }
                if (inputImage == null) throw new IOException("Không đọc được ảnh. Hãy chọn ảnh JPG hoặc PNG.");
                resultImage = null; before.setImageBitmap(inputImage); after.setImageDrawable(null);
                show("Đã chọn ảnh. Bấm Khôi phục để chạy.");
            } else if (request == PICK_MODEL) {
                setBusy(true); show("Đang nhập và kiểm tra mô hình…");
                worker.execute(() -> importModel(uri));
            } else if (request == SAVE_IMAGE) {
                if (resultImage == null) throw new IOException("Chưa có ảnh kết quả.");
                try (OutputStream out = getContentResolver().openOutputStream(uri)) { resultImage.compress(Bitmap.CompressFormat.PNG, 100, out); }
                show("Đã lưu ảnh PNG.");
            } else if (request == SAVE_CSV) {
                try (InputStream in = new FileInputStream(new File(getFilesDir(), "benchmark.csv"));
                     OutputStream out = getContentResolver().openOutputStream(uri)) { copy(in, out); }
                show("Đã xuất CSV.");
            }
        } catch (Exception e) { show("Lỗi: " + e.getMessage()); Log.e(TAG, "File operation failed", e); }
    }
    private void importModel(Uri uri) {
        File directory = new File(getFilesDir(), "models"); directory.mkdirs();
        File temporary = new File(directory, "import.tmp");
        try {
            try (InputStream in = getContentResolver().openInputStream(uri); OutputStream out = new FileOutputStream(temporary)) { ModelFiles.copyLimited(in, out, 1500000000L); }
            boolean zipped;
            try (InputStream in = new FileInputStream(temporary)) { zipped = in.read() == 'P' && in.read() == 'K'; }
            String name;
            if (zipped) {
                name = modelFiles.importBundle(temporary); temporary.delete();
            } else {
                try (Interpreter interpreter = new Interpreter(temporary)) { ModelFiles.validate(interpreter, null); }
                name = "import_" + sha256(temporary).substring(0, 12) + ".tflite";
                File destination = new File(directory, name);
                if (destination.exists()) temporary.delete();
                else if (!temporary.renameTo(destination)) throw new IOException("Không lưu được mô hình.");
            }
            runOnUiThread(() -> { reloadModels(); modelPicker.setSelection(models.indexOf(name)); show("Đã nhập " + name); setBusy(false); });
        } catch (Exception e) {
            temporary.delete();
            runOnUiThread(() -> { show("Không nhập được: " + e.getMessage()); setBusy(false); });
        }
    }
    private static void copy(InputStream in, OutputStream out) throws IOException {
        byte[] buffer = new byte[65536]; int count;
        while ((count = in.read(buffer)) != -1) out.write(buffer, 0, count);
    }
    private void setBusy(boolean value) {
        if (value) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        busy = value; runButton.setEnabled(!value && !models.isEmpty()); imageButton.setEnabled(!value);
        modelButton.setEnabled(!value); modelPicker.setEnabled(!value);
        taskPicker.setEnabled(!value);
    }
    private File modelFile(String name) throws IOException {
        File local = new File(new File(getFilesDir(), "models"), name);
        if (local.exists()) return local;
        File out = new File(getCacheDir(), name);
        if (!out.exists()) try (InputStream in = getAssets().open("models/" + name); OutputStream stream = new FileOutputStream(out)) { copy(in, stream); }
        return out;
    }
    private void runSelected(boolean smoke) {
        if (busy) return;
        if (models.isEmpty()) { show("Chưa có mô hình .tflite. Hãy chuyển đổi hoặc nhập mô hình trước."); return; }
        if (!smoke && inputImage == null) { show("Hãy chọn ảnh trước."); return; }
        String name = models.get(modelPicker.getSelectedItemPosition());
        int task = smoke ? getIntent().getIntExtra("task", 1) : Math.max(0, taskPicker.getSelectedItemPosition());
        Bitmap selectedImage = inputImage;
        setBusy(true); show("Đang chạy " + name + ". Một lần làm nóng và ba lần đo…");
        worker.execute(() -> {
            try {
                File model = modelFile(name);
                String hash = sha256(model);
                ModelFiles.Config config = modelFiles.configuration(name);
                if (config != null && !hash.equals(config.hash)) throw new IOException("SHA256 mô hình không khớp metadata.");
                boolean xnnpack = getIntent().getBooleanExtra("xnnpack", config == null || config.useXnnpack);
                Interpreter.Options options = new Interpreter.Options().setNumThreads(4).setUseXNNPACK(xnnpack);
                try (Interpreter interpreter = new Interpreter(model, options)) {
                    ModelFiles.Contract contract = ModelFiles.validate(interpreter, config);
                    int size = contract.size;
                    Bitmap sample;
                    if (smoke) {
                        sample = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
                        int[] p = new int[size * size];
                        for (int i = 0; i < p.length; i++) p[i] = Color.rgb(i * 17 % 256, (i * 17 + 73) % 256, (i * 17 + 146) % 256);
                        sample.setPixels(p, 0, size, 0, 0, size, size);
                    } else {
                        int side = Math.min(selectedImage.getWidth(), selectedImage.getHeight());
                        Bitmap crop = Bitmap.createBitmap(selectedImage, (selectedImage.getWidth() - side) / 2,
                                (selectedImage.getHeight() - side) / 2, side, side);
                        sample = Bitmap.createScaledBitmap(crop, size, size, true);
                    }
                    ByteBuffer input = ByteBuffer.allocateDirect(size * size * 3 * 4).order(ByteOrder.nativeOrder());
                    ByteBuffer output = ByteBuffer.allocateDirect(input.capacity()).order(ByteOrder.nativeOrder());
                    int[] pixels = new int[size * size]; sample.getPixels(pixels, 0, size, 0, 0, size, size);
                    for (int p : pixels) { input.putFloat(Color.red(p) / 255f); input.putFloat(Color.green(p) / 255f); input.putFloat(Color.blue(p) / 255f); }
                    ByteBuffer text = config == null || !config.hasText ? null : modelFiles.embedding(name, config, task);
                    Object[] inputs = new Object[interpreter.getInputTensorCount()];
                    inputs[contract.image] = input;
                    if (text != null) inputs[contract.text] = text;
                    Map<Integer, Object> outputs = Collections.singletonMap(0, output);
                    input.rewind(); interpreter.runForMultipleInputsOutputs(inputs, outputs);
                    double[] times = new double[3];
                    for (int i = 0; i < times.length; i++) {
                        input.rewind(); output.rewind(); if (text != null) text.rewind(); long start = System.nanoTime();
                        interpreter.runForMultipleInputsOutputs(inputs, outputs); times[i] = (System.nanoTime() - start) / 1e6;
                    }
                    output.rewind();
                    float[] raw = new float[size * size * 3];
                    output.asFloatBuffer().get(raw);
                    for (int i = 0; i < pixels.length; i++) pixels[i] = Color.rgb(channel(raw[i * 3]), channel(raw[i * 3 + 1]), channel(raw[i * 3 + 2]));
                    Bitmap restored = Bitmap.createBitmap(pixels, size, size, Bitmap.Config.ARGB_8888);
                    String prompt = config == null || !config.hasText ? "" : "\nPrompt=" + config.labels[task] + ": " + config.prompts[task];
                    String parity = "\nBackend=" + (xnnpack ? "XNNPACK CPU" : "builtin CPU") + prompt + (smoke ? compareGolden(name, config, task, raw) : "");
                    String message = String.format(Locale.US, "%s · %d×%d\nTrung bình %.1f ms; nhỏ nhất %.1f ms\nPSS toàn ứng dụng: %d KB\nSHA256: %s%s", name, size, size,
                            Arrays.stream(times).average().orElse(0), Arrays.stream(times).min().orElse(0), Debug.getPss(), hash.substring(0, 16), parity);
                    appendCsv(name, hash, size, times, parity);
                    Log.i(TAG, "INFERENCE_OK " + message);
                    try (OutputStream saved = new FileOutputStream(new File(getFilesDir(), "last-output.png"))) { restored.compress(Bitmap.CompressFormat.PNG, 100, saved); }
                    runOnUiThread(() -> { resultImage = restored; before.setImageBitmap(sample); after.setImageBitmap(restored); show(message); setBusy(false); });
                }
            } catch (Throwable e) {
                Log.e(TAG, "INFERENCE_FAILED", e);
                runOnUiThread(() -> { show("Chạy thất bại: " + e.getClass().getSimpleName() + ": " + e.getMessage()); setBusy(false); });
            }
        });
    }
    private String compareGolden(String name, ModelFiles.Config config, int task, float[] actual) throws IOException {
        // Absence of a golden file must never be reported as a numerical pass.
        String golden = config == null ? name + ".output.f32" : ModelFiles.sibling(name, config.goldens[config.hasText ? task : 0]);
        try (InputStream stream = modelFiles.open(golden)) {
            ByteArrayOutputStream collected = new ByteArrayOutputStream();
            copy(stream, collected);
            byte[] bytes = collected.toByteArray();
            if (bytes.length != actual.length * 4) throw new IOException("Sai kích thước golden output.");
            FloatBuffer expected = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
            double max = 0, sum = 0;
            for (float v : actual) { float reference = expected.get(); if (!Float.isFinite(v) || !Float.isFinite(reference)) throw new IOException("Đầu ra/golden NaN/Inf."); double delta = Math.abs(v - reference); max = Math.max(max, delta); sum += delta; }
            String result = String.format(Locale.US, "\nGolden MAE=%.7f, max=%.7f, %s", sum / actual.length, max, max <= 0.002 && sum / actual.length <= 0.0005 ? "PASS" : "FAIL");
            Log.i(TAG, "PARITY" + result); return result;
        } catch (FileNotFoundException e) { return "\nKhông có golden output để đối chiếu."; }
    }
    private static int channel(float value) {
        if (!Float.isFinite(value)) throw new IllegalArgumentException("Đầu ra có NaN/Inf.");
        return Math.round(Math.max(0, Math.min(1, value)) * 255);
    }
    private static String sha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(file)) { byte[] buffer = new byte[65536]; int n; while ((n = in.read(buffer)) != -1) digest.update(buffer, 0, n); }
        StringBuilder result = new StringBuilder(); for (byte b : digest.digest()) result.append(String.format("%02x", b & 255)); return result.toString();
    }
    private void appendCsv(String name, String hash, int size, double[] times, String parity) throws IOException {
        File file = new File(getFilesDir(), "benchmark.csv"); boolean header = !file.exists();
        try (PrintWriter out = new PrintWriter(new FileOutputStream(file, true))) {
            if (header) out.println("timestamp_ms,device,android,model,sha256,input_size,threads,run1_ms,run2_ms,run3_ms,app_pss_kb,parity");
            out.printf(Locale.US, "%d,\"%s\",%s,\"%s\",%s,%d,4,%.3f,%.3f,%.3f,%d,\"%s\"%n", System.currentTimeMillis(),
                    (Build.MANUFACTURER + " " + Build.MODEL).replace("\"", "\"\""), Build.VERSION.RELEASE, name.replace("\"", "\"\""), hash, size,
                    times[0], times[1], times[2], Debug.getPss(), parity.replace("\n", " ").replace("\"", "\"\""));
        }
    }
    @Override protected void onDestroy() { worker.shutdown(); super.onDestroy(); }
}
