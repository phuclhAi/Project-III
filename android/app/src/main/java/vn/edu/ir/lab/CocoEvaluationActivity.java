package vn.edu.ir.lab;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.os.Build;
import android.os.Bundle;
import android.util.AtomicFile;
import android.util.Log;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class CocoEvaluationActivity extends Activity {
    private static final String TAG = "IRLabCOCO";
    private static final int EXPORT = 1;
    private static final String[] KEYS = {"clean", "noisy", "mirage"};
    private static final String[] LABELS = {"Ảnh gốc", "Ảnh nhiễu σ=25", "Ảnh khôi phục MIRAGE"};
    private static final ExecutorService WORKER = Executors.newSingleThreadExecutor();
    private JSONObject manifest;
    private JSONArray samples;
    private JSONArray categories;
    private Spinner picker;
    private TextView status;
    private Button run, export;
    private ImageView[] previews;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(24, 20, 24, 24);
        body.setOnApplyWindowInsetsListener((view, insets) -> {
            body.setPadding(24, 20 + insets.getSystemWindowInsetTop(), 24, 24 + insets.getSystemWindowInsetBottom());
            return insets;
        });
        ScrollView scroll = new ScrollView(this);
        scroll.addView(body);
        setContentView(scroll);
        TextView title = new TextView(this);
        title.setTextSize(23);
        title.setText("Đánh giá MIRAGE với YOLACT");
        body.addView(title);
        try {
            manifest = loadManifest();
            samples = manifest.getJSONArray("sample_ids");
            categories = manifest.getJSONArray("categories");
            if (samples.length() == 0 || categories.length() != 80 || manifest.getInt("restore_max_edge") != 0) {
                throw new IOException("Bộ ảnh hoặc cấu hình COCO không khớp");
            }
        } catch (Exception error) {
            title.setText("Không mở được bộ ảnh COCO: " + error.getMessage());
            return;
        }
        picker = new Spinner(this);
        String[] choices = new String[samples.length()];
        for (int i = 0; i < choices.length; i++) choices[i] = "Ảnh COCO " + samples.optInt(i);
        picker.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, choices));
        body.addView(picker);
        run = new Button(this);
        run.setText("Chạy ảnh đã chọn");
        run.setOnClickListener(view -> evaluate(samples.optInt(picker.getSelectedItemPosition())));
        body.addView(run);
        export = new Button(this);
        export.setText("Xuất kết quả JSON");
        export.setOnClickListener(view -> export());
        body.addView(export);
        status = new TextView(this);
        status.setTextIsSelectable(true);
        status.setText("Chọn ảnh để so sánh mask YOLACT trước và sau khôi phục.");
        body.addView(status);
        previews = new ImageView[KEYS.length];
        for (int i = 0; i < KEYS.length; i++) {
            TextView caption = new TextView(this);
            caption.setText(LABELS[i]);
            body.addView(caption);
            previews[i] = new ImageView(this);
            previews[i].setAdjustViewBounds(true);
            previews[i].setMaxHeight(650);
            body.addView(previews[i], new LinearLayout.LayoutParams(-1, -2));
        }
    }

    private JSONObject loadManifest() throws Exception {
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                getAssets().open("yolact/examples.json"), StandardCharsets.UTF_8))) {
            StringBuilder text = new StringBuilder();
            for (String line; (line = reader.readLine()) != null;) text.append(line);
            return new JSONObject(text.toString());
        }
    }

    private Bitmap loadBitmap(int id, String key) throws IOException {
        try (var stream = getAssets().open("yolact/examples/" + id + "/" + key + ".png")) {
            Bitmap image = BitmapFactory.decodeStream(stream);
            if (image == null) throw new IOException("Không đọc được ảnh " + id);
            return image;
        }
    }

    private void evaluate(int id) {
        setBusy(true);
        for (ImageView preview : previews) preview.setImageDrawable(null);
        status.setText("Đang chạy ảnh COCO " + id + "…");
        WORKER.execute(() -> {
            try (YolactRunner detector = new YolactRunner(this); MirageTiles mirage = new MirageTiles(this)) {
                Bitmap clean = loadBitmap(id, "clean");
                Bitmap noisy = loadBitmap(id, "noisy");
                int width = clean.getWidth(), height = clean.getHeight();
                long startRestore = System.nanoTime();
                int tiles = MirageTiles.tileCount(noisy);
                Bitmap restored = mirage.restore(noisy, count ->
                        runOnUiThread(() -> status.setText("MIRAGE · ô " + count + "/" + tiles)));
                double restoreMs = YolactRunner.millis(startRestore);
                Bitmap[] frames = {clean, noisy, restored};
                Bitmap[] overlays = new Bitmap[frames.length];
                JSONObject variants = new JSONObject();
                StringBuilder summary = new StringBuilder("Ảnh COCO " + id + " · CPU 4 luồng\n");
                for (int i = 0; i < frames.length; i++) {
                    String label = LABELS[i];
                    runOnUiThread(() -> status.setText("Đang chạy YOLACT · " + label));
                    YolactRunner.Result result = detector.run(frames[i]);
                    overlays[i] = overlay(frames[i], result);
                    variants.put(KEYS[i], encode(id, width, height, result, KEYS[i].equals("mirage") ? restoreMs : 0));
                    long visible = result.detections().stream().filter(d -> d.score() >= .30f).count();
                    summary.append(String.format(Locale.US, "%s — %d đối tượng (điểm ≥ 0,30), YOLACT %.0f ms\n",
                            label, visible, result.totalMs()));
                }
                summary.append(String.format(Locale.US, "MIRAGE %.0f ms", restoreMs));
                JSONObject record = new JSONObject().put("image_id", id).put("variants", variants);
                saveResult(record);
                Log.i(TAG, "COCO_COMPLETED image_id=" + id + " mirage_ms=" + restoreMs);
                runOnUiThread(() -> {
                    for (int i = 0; i < overlays.length; i++) previews[i].setImageBitmap(overlays[i]);
                    status.setText(summary.toString());
                    setBusy(false);
                });
            } catch (Exception error) {
                Log.e(TAG, "COCO_EVAL_FAILED", error);
                runOnUiThread(() -> { status.setText("Chạy thất bại: " + error.getMessage()); setBusy(false); });
            }
        });
    }

    private JSONObject encode(int id, int width, int height, YolactRunner.Result result, double restoreMs) throws Exception {
        JSONArray detections = new JSONArray();
        for (YolactRunner.Detection detection : result.detections()) {
            float[] box = detection.box();
            JSONObject segmentation = new JSONObject().put("size", new JSONArray().put(height).put(width))
                    .put("counts", YolactRunner.encodeMask(detection.mask(), width, height));
            detections.put(new JSONObject().put("image_id", id)
                    .put("category_id", categories.getJSONObject(detection.label()).getInt("id"))
                    .put("score", detection.score())
                    .put("bbox", new JSONArray().put(box[0] * width).put(box[1] * height)
                            .put((box[2] - box[0]) * width).put((box[3] - box[1]) * height))
                    .put("segmentation", segmentation));
        }
        return new JSONObject().put("detections", detections).put("yolact_invoke_ms", result.invokeMs())
                .put("yolact_total_ms", result.totalMs()).put("mirage_ms", restoreMs);
    }

    private Bitmap overlay(Bitmap source, YolactRunner.Result result) throws Exception {
        int width = source.getWidth(), height = source.getHeight();
        int[] pixels = new int[width * height];
        source.getPixels(pixels, 0, width, 0, 0, width, height);
        for (YolactRunner.Detection detection : result.detections()) {
            if (detection.score() < .30f) break;
            int tint = color(detection.label());
            for (int i = 0; i < pixels.length; i++) {
                if (detection.mask()[i]) pixels[i] = Color.rgb((Color.red(pixels[i]) + Color.red(tint)) / 2,
                        (Color.green(pixels[i]) + Color.green(tint)) / 2, (Color.blue(pixels[i]) + Color.blue(tint)) / 2);
            }
        }
        Bitmap bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        bitmap.setPixels(pixels, 0, width, 0, 0, width, height);
        Canvas canvas = new Canvas(bitmap);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        paint.setStrokeWidth(2);
        paint.setTextSize(Math.max(12, width / 40f));
        for (YolactRunner.Detection detection : result.detections()) {
            if (detection.score() < .30f) break;
            paint.setColor(color(detection.label()));
            float[] box = detection.box();
            paint.setStyle(Paint.Style.STROKE);
            canvas.drawRect(box[0] * width, box[1] * height, box[2] * width, box[3] * height, paint);
            paint.setStyle(Paint.Style.FILL);
            canvas.drawText(categories.getJSONObject(detection.label()).getString("name"), box[0] * width,
                    Math.max(paint.getTextSize(), box[1] * height), paint);
        }
        return bitmap;
    }

    private static int color(int label) { return Color.HSVToColor(new float[]{(label * 47) % 360, .82f, 1}); }

    private AtomicFile resultsFile() { return new AtomicFile(new File(getFilesDir(), "yolact-coco-results.json")); }

    private void saveResult(JSONObject record) throws Exception {
        AtomicFile file = resultsFile();
        JSONObject results = file.getBaseFile().exists()
                ? new JSONObject(new String(file.readFully(), StandardCharsets.UTF_8)) : new JSONObject();
        String experiment = manifest.getString("experiment_sha256");
        if (!experiment.equals(results.optString("experiment_sha256"))) {
            results = new JSONObject().put("experiment_sha256", experiment).put("manifest", manifest)
                    .put("device", Build.MANUFACTURER + " " + Build.MODEL).put("android", Build.VERSION.RELEASE)
                    .put("threads", 4).put("images", new JSONObject());
        }
        results.getJSONObject("images").put(Integer.toString(record.getInt("image_id")), record);
        var stream = file.startWrite();
        try {
            stream.write(results.toString().getBytes(StandardCharsets.UTF_8));
            file.finishWrite(stream);
        } catch (IOException error) {
            file.failWrite(stream);
            throw error;
        }
    }

    private void export() {
        if (!resultsFile().getBaseFile().exists()) { status.setText("Hãy chạy ít nhất một ảnh trước khi xuất."); return; }
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/json")
                .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE, "yolact-coco-results.json");
        startActivityForResult(intent, EXPORT);
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != EXPORT || result != RESULT_OK || data == null || data.getData() == null) return;
        setBusy(true);
        WORKER.execute(() -> {
            String message;
            try (FileInputStream in = resultsFile().openRead(); var out = getContentResolver().openOutputStream(data.getData())) {
                if (out == null) throw new IOException("Không mở được tệp đích");
                byte[] buffer = new byte[65536];
                for (int n; (n = in.read(buffer)) >= 0;) out.write(buffer, 0, n);
                message = "Đã xuất kết quả JSON.";
            } catch (IOException error) { message = "Không xuất được: " + error.getMessage(); }
            String finalMessage = message;
            runOnUiThread(() -> { status.setText(finalMessage); setBusy(false); });
        });
    }

    private void setBusy(boolean busy) {
        run.setEnabled(!busy);
        export.setEnabled(!busy);
        picker.setEnabled(!busy);
        if (busy) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

}
