package vn.edu.ir.lab;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import org.json.JSONArray;
import org.tensorflow.lite.Interpreter;

import java.io.FileInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

final class YolactRunner implements AutoCloseable {
    static final String MODEL = "yolact/yolact.tflite";
    static final int SIZE = 550, ANCHORS = 19248, CLASSES = 81, COEFF = 32, PROTO = 138;
    private static final int TOP_PER_CLASS = 200, MAX_DETECTIONS = 100;
    private static final float SCORE = .05f, IOU = .5f;
    private static final float[] MEAN = {103.94f, 116.78f, 123.68f};
    private static final float[] STD = {57.38f, 57.12f, 58.40f};
    private final Interpreter runtime;
    private final float[] priors = new float[ANCHORS * 4];
    private final ByteBuffer input = floats(3 * SIZE * SIZE);
    private final ByteBuffer location = floats(ANCHORS * 4);
    private final ByteBuffer confidence = floats(ANCHORS * CLASSES);
    private final ByteBuffer coefficients = floats(ANCHORS * COEFF);
    private final ByteBuffer prototypes = floats(PROTO * PROTO * COEFF);
    private final Map<Integer, Object> outputs = new HashMap<>();

    record Candidate(int anchor, int label, float score) {}
    record Detection(int label, float score, float[] box, boolean[] mask) {}
    record Result(List<Detection> detections, double invokeMs, double totalMs) {}

    YolactRunner(Context context) throws IOException {
        try (DataInputStream stream = new DataInputStream(context.getAssets().open("yolact/priors.bin"))) {
            byte[] bytes = new byte[ANCHORS * 4 * Float.BYTES];
            stream.readFully(bytes);
            if (stream.read() != -1) {
                throw new IOException("Priors YOLACT sai kích thước");
            }
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(priors);
        }
        runtime = openModel(context, MODEL);
        try {
            if (!Arrays.equals(runtime.getInputTensor(0).shape(), new int[]{1, 3, SIZE, SIZE})) {
                throw new IllegalArgumentException("Đầu vào YOLACT sai kích thước");
            }
            for (int i = 0; i < runtime.getOutputTensorCount(); i++) {
                int[] shape = runtime.getOutputTensor(i).shape();
                if (Arrays.equals(shape, new int[]{1, ANCHORS, 4})) outputs.put(i, location);
                if (Arrays.equals(shape, new int[]{1, ANCHORS, CLASSES})) outputs.put(i, confidence);
                if (Arrays.equals(shape, new int[]{1, ANCHORS, COEFF})) outputs.put(i, coefficients);
                if (Arrays.equals(shape, new int[]{1, PROTO, PROTO, COEFF})) outputs.put(i, prototypes);
            }
            if (outputs.size() != 4 || runtime.getOutputTensorCount() != 4) {
                throw new IllegalArgumentException("Đầu ra YOLACT sai kích thước");
            }
        } catch (RuntimeException error) {
            runtime.close();
            throw error;
        }
    }

    static Interpreter openModel(Context context, String asset) throws IOException {
        try (AssetFileDescriptor descriptor = context.getAssets().openFd(asset);
             FileInputStream file = new FileInputStream(descriptor.getFileDescriptor())) {
            return new Interpreter(file.getChannel().map(FileChannel.MapMode.READ_ONLY,
                    descriptor.getStartOffset(), descriptor.getDeclaredLength()),
                    new Interpreter.Options().setNumThreads(4).setUseXNNPACK(true));
        }
    }

    static ByteBuffer floats(int count) {
        return ByteBuffer.allocateDirect(count * Float.BYTES).order(ByteOrder.nativeOrder());
    }

    Result run(Bitmap image) {
        long start = System.nanoTime();
        Bitmap resized = Bitmap.createScaledBitmap(image, SIZE, SIZE, true);
        int[] pixels = new int[SIZE * SIZE];
        resized.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        if (resized != image) resized.recycle();
        input.clear();
        for (int channel = 0; channel < 3; channel++) {
            for (int pixel : pixels) input.putFloat((((pixel >> (8 * channel)) & 255) - MEAN[channel]) / STD[channel]);
        }
        input.rewind();
        for (Object output : outputs.values()) ((ByteBuffer) output).rewind();
        long invokeStart = System.nanoTime();
        runtime.runForMultipleInputsOutputs(new Object[]{input}, outputs);
        double invokeMs = millis(invokeStart);

        float[] loc = array(location);
        float[] conf = array(confidence);
        float[] coeff = array(coefficients);
        float[] proto = array(prototypes);
        float[][] boxes = new float[ANCHORS][4];
        for (int anchor = 0; anchor < ANCHORS; anchor++) {
            int i = 4 * anchor;
            float cx = priors[i] + loc[i] * .1f * priors[i + 2];
            float cy = priors[i + 1] + loc[i + 1] * .1f * priors[i + 3];
            float hw = priors[i + 2] * (float) Math.exp(loc[i + 2] * .2f) / 2;
            float hh = priors[i + 3] * (float) Math.exp(loc[i + 3] * .2f) / 2;
            boxes[anchor] = new float[]{cx - hw, cy - hh, cx + hw, cy + hh};
        }
        List<Candidate> candidates = fastNms(conf, boxes);
        List<Detection> detections = new ArrayList<>(candidates.size());
        for (Candidate candidate : candidates) {
            float[] box = boxes[candidate.anchor()].clone();
            for (int i = 0; i < 4; i++) box[i] = Math.max(0, Math.min(1, box[i]));
            boolean[] mask = mask(proto, coeff, candidate.anchor(), box, image.getWidth(), image.getHeight());
            detections.add(new Detection(candidate.label(), candidate.score(), box, mask));
        }
        return new Result(detections, invokeMs, millis(start));
    }

    private static float[] array(ByteBuffer buffer) {
        buffer.rewind();
        float[] result = new float[buffer.remaining() / Float.BYTES];
        buffer.asFloatBuffer().get(result);
        for (float value : result) if (!Float.isFinite(value)) throw new IllegalStateException("YOLACT trả NaN/Inf");
        return result;
    }

    private static List<Candidate> fastNms(float[] confidence, float[][] boxes) {
        Comparator<Candidate> order = Comparator.comparingDouble(Candidate::score).reversed()
                .thenComparingInt(Candidate::label).thenComparingInt(Candidate::anchor);
        List<Candidate> kept = new ArrayList<>();
        for (int cls = 1; cls < CLASSES; cls++) {
            List<Candidate> members = new ArrayList<>();
            for (int anchor = 0; anchor < ANCHORS; anchor++) {
                float score = confidence[anchor * CLASSES + cls];
                if (score > SCORE) members.add(new Candidate(anchor, cls - 1, score));
            }
            members.sort(order);
            int count = Math.min(members.size(), TOP_PER_CLASS);
            for (int i = 0; i < count; i++) {
                Candidate current = members.get(i);
                boolean suppressed = false;
                for (int j = 0; j < i; j++) {
                    if (iou(boxes[current.anchor()], boxes[members.get(j).anchor()]) > IOU) {
                        suppressed = true;
                        break;
                    }
                }
                if (!suppressed) kept.add(current);
            }
        }
        kept.sort(order);
        return kept.subList(0, Math.min(MAX_DETECTIONS, kept.size()));
    }

    private static float iou(float[] a, float[] b) {
        float width = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
        float height = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
        float inter = width * height;
        return inter / Math.max(1e-12f, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
    }

    private static boolean[] mask(float[] proto, float[] coeff, int anchor, float[] box, int width, int height) {
        float[] cropped = new float[PROTO * PROTO];
        for (int y = 0; y < PROTO; y++) {
            if (y < box[1] * PROTO - 1 || y >= box[3] * PROTO + 1) continue;
            for (int x = 0; x < PROTO; x++) {
                if (x < box[0] * PROTO - 1 || x >= box[2] * PROTO + 1) continue;
                int i = y * PROTO + x;
                float logit = 0;
                for (int k = 0; k < COEFF; k++) logit += proto[i * COEFF + k] * coeff[anchor * COEFF + k];
                cropped[i] = (float) (1 / (1 + Math.exp(-logit)));
            }
        }
        boolean[] result = new boolean[width * height];
        for (int y = 0; y < height; y++) {
            float sy = Math.max(0, Math.min(PROTO - 1, (y + .5f) * PROTO / height - .5f));
            int y0 = (int) sy, y1 = Math.min(y0 + 1, PROTO - 1);
            float wy = sy - y0;
            for (int x = 0; x < width; x++) {
                float sx = Math.max(0, Math.min(PROTO - 1, (x + .5f) * PROTO / width - .5f));
                int x0 = (int) sx, x1 = Math.min(x0 + 1, PROTO - 1);
                float wx = sx - x0;
                float top = cropped[y0 * PROTO + x0] * (1 - wx) + cropped[y0 * PROTO + x1] * wx;
                float bottom = cropped[y1 * PROTO + x0] * (1 - wx) + cropped[y1 * PROTO + x1] * wx;
                result[y * width + x] = top * (1 - wy) + bottom * wy > .5f;
            }
        }
        return result;
    }

    static JSONArray encodeMask(boolean[] mask, int width, int height) {
        JSONArray runs = new JSONArray();
        boolean value = false;
        int length = 0;
        for (int x = 0; x < width; x++) {
            for (int y = 0; y < height; y++) {
                boolean pixel = mask[y * width + x];
                if (pixel != value) {
                    runs.put(length);
                    length = 0;
                    value = pixel;
                }
                length++;
            }
        }
        return runs.put(length);
    }

    static double millis(long start) { return (System.nanoTime() - start) / 1_000_000.0; }

    @Override public void close() { runtime.close(); }
}
