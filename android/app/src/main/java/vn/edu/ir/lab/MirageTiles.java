package vn.edu.ir.lab;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import org.tensorflow.lite.Interpreter;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.function.IntConsumer;

final class MirageTiles implements AutoCloseable {
    private static final int TILE = 128, STRIDE = 96, RAMP = 32;
    private final Interpreter runtime;
    private final ByteBuffer input = YolactRunner.floats(TILE * TILE * 3);
    private final ByteBuffer output = YolactRunner.floats(TILE * TILE * 3);

    MirageTiles(Context context) throws IOException {
        runtime = YolactRunner.openModel(context, "models/mirage_small_5d_128_fp32.tflite");
    }

    static int tileCount(Bitmap image) {
        return starts(Math.max(image.getWidth(), TILE)).size() * starts(Math.max(image.getHeight(), TILE)).size();
    }

    Bitmap restore(Bitmap image, IntConsumer progress) {
        int width = image.getWidth(), height = image.getHeight();
        int[] pixels = new int[width * height];
        image.getPixels(pixels, 0, width, 0, 0, width, height);
        float[] accumulated = new float[pixels.length * 3];
        float[] weights = new float[pixels.length];
        int completed = 0;
        for (int y0 : starts(Math.max(height, TILE))) {
            for (int x0 : starts(Math.max(width, TILE))) {
                input.clear();
                for (int y = 0; y < TILE; y++) {
                    for (int x = 0; x < TILE; x++) {
                        int pixel = pixels[Math.min(y0 + y, height - 1) * width + Math.min(x0 + x, width - 1)];
                        input.putFloat(Color.red(pixel) / 255f);
                        input.putFloat(Color.green(pixel) / 255f);
                        input.putFloat(Color.blue(pixel) / 255f);
                    }
                }
                input.rewind();
                output.rewind();
                runtime.run(input, output);
                output.rewind();
                FloatBuffer values = output.asFloatBuffer();
                for (int y = 0; y < TILE && y0 + y < height; y++) {
                    for (int x = 0; x < TILE && x0 + x < width; x++) {
                        int pixel = (y0 + y) * width + x0 + x;
                        float weight = ramp(x) * ramp(y);
                        weights[pixel] += weight;
                        for (int channel = 0; channel < 3; channel++) {
                            float value = values.get((y * TILE + x) * 3 + channel);
                            if (!Float.isFinite(value)) throw new IllegalStateException("MIRAGE trả NaN/Inf");
                            accumulated[pixel * 3 + channel] += value * weight;
                        }
                    }
                }
                progress.accept(++completed);
            }
        }
        for (int i = 0; i < pixels.length; i++) {
            pixels[i] = Color.rgb(pixel(accumulated[3 * i] / weights[i]),
                    pixel(accumulated[3 * i + 1] / weights[i]), pixel(accumulated[3 * i + 2] / weights[i]));
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888);
    }

    private static List<Integer> starts(int length) {
        List<Integer> positions = new ArrayList<>();
        for (int p = 0; p < length - TILE; p += STRIDE) positions.add(p);
        positions.add(length - TILE);
        return positions;
    }

    private static float ramp(int n) { return (float) Math.min(RAMP, Math.min(n + 1, TILE - n)) / RAMP; }
    private static int pixel(float value) { return (int) Math.rint(Math.max(0, Math.min(1, value)) * 255f); }

    @Override public void close() { runtime.close(); }
}
