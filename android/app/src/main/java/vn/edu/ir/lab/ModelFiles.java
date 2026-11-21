package vn.edu.ir.lab;

import android.content.Context;
import org.json.JSONArray;
import org.json.JSONObject;
import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;
import java.util.zip.*;

/** Model sidecars keep the image/text contract and exact benchmark prompts together. */
final class ModelFiles {
    private final Context context;
    ModelFiles(Context context) { this.context = context; }

    InputStream open(String name) throws IOException {
        File local = new File(new File(context.getFilesDir(), "models"), name);
        if (local.isFile()) return new FileInputStream(local);
        return context.getAssets().open("models/" + name);
    }

    static String sibling(String model, String file) throws IOException {
        if (!file.matches("[A-Za-z0-9_.-]+") || file.equals(".") || file.equals(".."))
            throw new IOException("Tên file trong gói mô hình không hợp lệ.");
        int slash = model.lastIndexOf('/');
        return (slash < 0 ? "" : model.substring(0, slash + 1)) + file;
    }

    Config configuration(String name) throws Exception {
        try (InputStream in = open(name + ".json")) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            copyLimited(in, out, 131072);
            return new Config(new JSONObject(out.toString(StandardCharsets.UTF_8.name())));
        } catch (FileNotFoundException e) { return null; }
    }

    static final class Config {
        final boolean hasText;
        final boolean useXnnpack;
        final String hash, embeddingFile;
        final String[] labels, prompts, goldens;
        Config(JSONObject json) throws Exception {
            String kind = json.getString("kind");
            if (json.getInt("format") != 1 || !(kind.equals("image_text_512") || kind.equals("image_rgb")))
                throw new IOException("Chưa hỗ trợ loại gói mô hình này.");
            hasText = kind.equals("image_text_512");
            useXnnpack = json.optBoolean("use_xnnpack", true);
            hash = json.getString("model_sha256");
            if (!hash.matches("[a-f0-9]{64}")) throw new IOException("Thiếu SHA256 mô hình.");
            if (!hasText) {
                embeddingFile = ""; labels = new String[0]; prompts = new String[0];
                goldens = new String[]{json.getString("golden_file")}; sibling("", goldens[0]);
                return;
            }
            embeddingFile = json.getString("embeddings_file");
            sibling("", embeddingFile);
            JSONArray lab = json.getJSONArray("prompt_labels"), text = json.getJSONArray("prompts"), gold = json.getJSONArray("golden_files");
            int count = lab.length();
            JSONArray shape = json.getJSONArray("embedding_shape");
            if (count < 1 || count > 32 || text.length() != count || gold.length() != count ||
                    shape.length() != 2 || shape.getInt(0) != count || shape.getInt(1) != 512)
                throw new IOException("Danh sách prompt/embedding không khớp.");
            labels = new String[count]; prompts = new String[count]; goldens = new String[count];
            for (int i = 0; i < count; i++) {
                labels[i] = lab.getString(i); prompts[i] = text.getString(i); goldens[i] = gold.getString(i);
                sibling("", goldens[i]);
            }
        }
    }

    ByteBuffer embedding(String name, Config config, int task) throws IOException {
        if (task < 0 || task >= config.labels.length) throw new IOException("Prompt không hợp lệ.");
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (InputStream in = open(sibling(name, config.embeddingFile))) { copyLimited(in, out, config.labels.length * 512L * 4); }
        byte[] bytes = out.toByteArray();
        if (bytes.length != config.labels.length * 512 * 4) throw new IOException("Sai kích thước embedding.");
        FloatBuffer values = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        ByteBuffer result = ByteBuffer.allocateDirect(512 * 4).order(ByteOrder.nativeOrder());
        values.position(task * 512);
        for (int i = 0; i < 512; i++) {
            float value = values.get();
            if (!Float.isFinite(value)) throw new IOException("Embedding chứa NaN/Inf.");
            result.putFloat(value);
        }
        result.rewind(); return result;
    }

    static final class Contract {
        int image = -1, text = -1, size;
    }

    static Contract validate(Interpreter interpreter, Config config) {
        int count = interpreter.getInputTensorCount();
        boolean hasText = config != null && config.hasText;
        if (count != (hasText ? 2 : 1) || interpreter.getOutputTensorCount() != 1)
            throw new IllegalArgumentException("Mô hình cần một ảnh RGB; mô hình có prompt phải kèm gói metadata.");
        Contract contract = new Contract();
        int[] imageShape = null;
        for (int i = 0; i < count; i++) {
            if (interpreter.getInputTensor(i).dataType() != DataType.FLOAT32)
                throw new IllegalArgumentException("Đầu vào phải là float32.");
            for (int dim : interpreter.getInputTensor(i).shapeSignature())
                if (dim < 0) throw new IllegalArgumentException("Cần mô hình có kích thước cố định.");
            int[] s = interpreter.getInputTensor(i).shape();
            if (s.length == 4 && s[0] == 1 && s[3] == 3 && s[1] == s[2] && s[1] >= 8 && s[1] <= 512 && contract.image == -1) {
                contract.image = i; contract.size = s[1]; imageShape = s;
            } else if (hasText && Arrays.equals(s, new int[]{1, 512}) && contract.text == -1) contract.text = i;
            else throw new IllegalArgumentException("Chưa hỗ trợ kích thước đầu vào này.");
        }
        if (contract.image < 0 || (hasText && contract.text < 0) ||
                interpreter.getOutputTensor(0).dataType() != DataType.FLOAT32 ||
                !Arrays.equals(imageShape, interpreter.getOutputTensor(0).shape()))
            throw new IllegalArgumentException("Đầu ra cần float32 RGB cùng kích thước ảnh đầu vào.");
        return contract;
    }

    /** Extract flat model bundles into a private staging folder, then publish atomically. */
    String importBundle(File archive) throws Exception {
        File directory = new File(context.getFilesDir(), "models");
        File destination = new File(directory, "pack_" + sha256(archive).substring(0, 16));
        File stage = new File(directory, "stage_" + UUID.randomUUID());
        if (!stage.mkdirs()) throw new IOException("Không tạo được thư mục nhập mô hình.");
        try {
            String model = null;
            Set<String> entries = new HashSet<>();
            long total = 0;
            try (ZipInputStream zip = new ZipInputStream(new FileInputStream(archive))) {
                ZipEntry entry;
                while ((entry = zip.getNextEntry()) != null) {
                    String name = entry.getName(); sibling("", name);
                    if (entry.isDirectory() || !entries.add(name) || entries.size() > 40 ||
                            !(name.endsWith(".tflite") || name.endsWith(".tflite.json") || name.endsWith(".f32")))
                        throw new IOException("Nội dung ZIP không phải gói mô hình hợp lệ.");
                    if (name.endsWith(".tflite")) {
                        if (model != null) throw new IOException("Mỗi gói chỉ chứa một mô hình.");
                        model = name;
                    }
                    try (OutputStream out = new FileOutputStream(new File(stage, name))) {
                        total += copyLimited(zip, out, 1500000000L - total);
                    }
                }
            }
            if (model == null) throw new IOException("Gói không có file .tflite.");
            Config config = configuration(stage.getName() + "/" + model);
            File file = new File(stage, model);
            if (config == null || !sha256(file).equals(config.hash)) throw new IOException("SHA256 mô hình không khớp metadata.");
            int size;
            try (Interpreter interpreter = new Interpreter(file)) { size = validate(interpreter, config).size; }
            String staged = stage.getName() + "/" + model;
            if (config.hasText) for (int task = 0; task < config.labels.length; task++) embedding(staged, config, task);
            for (String golden : config.goldens) {
                File expected = new File(stage, golden);
                if (!expected.isFile() || expected.length() != size * size * 3L * 4) throw new IOException("Thiếu/sai kích thước golden output.");
            }
            if (destination.exists()) {
                // An identical archive was already imported; verify before reusing it.
                if (!sha256(new File(destination, model)).equals(config.hash)) throw new IOException("Gói cũ bị thay đổi.");
            } else if (!stage.renameTo(destination)) throw new IOException("Không lưu được gói mô hình.");
            return destination.getName() + "/" + model;
        } finally {
            // Only this flat, private staging directory is ever removed.
            File[] files = stage.listFiles();
            if (files != null) for (File file : files) file.delete();
            stage.delete();
        }
    }

    static long copyLimited(InputStream in, OutputStream out, long limit) throws IOException {
        byte[] buffer = new byte[65536]; int n; long total = 0;
        while ((n = in.read(buffer)) != -1) {
            total += n;
            if (total > limit) throw new IOException("Gói mô hình vượt giới hạn dung lượng.");
            out.write(buffer, 0, n);
        }
        return total;
    }

    static String sha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(file)) { byte[] buffer = new byte[65536]; int n; while ((n = in.read(buffer)) != -1) digest.update(buffer, 0, n); }
        StringBuilder result = new StringBuilder(); for (byte b : digest.digest()) result.append(String.format("%02x", b & 255)); return result.toString();
    }
}
