package dev.hierarchos.unified;

import android.content.Context;
import android.net.Uri;
import android.database.Cursor;
import android.provider.OpenableColumns;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

final class Library {
    static final int MB = 1024 * 1024;
    private static final Map<String,Integer> LIMITS = Map.of(
        "tokenizer.json",16, "config.json",1, "hierarchos_rust_config.json",1,
        "tokenizer_config.json",1, "model.safetensors",64);

    /**
     * Stage one dataset stream in private storage. There is no aggregate
     * file-size or record ceiling: the provider stream is copied in bounded
     * chunks, unknown-length providers work, progress is reported and
     * cancellation is honored between chunks. Records are parsed, validated and
     * tokenized later by the shared native streaming reader; the dataset is
     * never held in memory as one string or byte array.
     */
    static JSONObject importDataset(Context app, Uri file,
            java.util.function.Consumer<String> progress,
            java.util.function.BooleanSupplier cancelled) throws Exception {
        File base = new File(app.getFilesDir(), "datasets");
        Files.createDirectories(base.toPath());
        String name = "dataset.jsonl";
        try (Cursor c = app.getContentResolver().query(file,
                new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int i = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (i >= 0 && c.getString(i) != null) name = c.getString(i);
            }
        }
        File dest = new File(base, UUID.randomUUID() + ".jsonl");
        Path part = datasetPart(base.toPath(), dest);
        boolean published = false;
        try {
            try (InputStream in = app.getContentResolver().openInputStream(file)) {
                if (in == null) throw new IOException("Cannot read dataset");
                try (java.io.FileOutputStream out = new java.io.FileOutputStream(part.toFile())) {
                    byte[] buf = new byte[262144];
                    long total = 0, next = 0;
                    for (int n; (n = in.read(buf)) != -1; ) {
                        if (cancelled.getAsBoolean()) throw Native.cancelled("Job stopped at a safe boundary");
                        if (base.getUsableSpace() <= 8L * MB)
                            throw new IOException("Not enough free storage for this dataset copy. Free space and retry.");
                        out.write(buf, 0, n);
                        total += n;
                        if (total >= next) {
                            progress.accept("Importing dataset · " + (total / MB) + " MiB");
                            next = total + 4L * MB;
                        }
                    }
                    out.getFD().sync();
                }
            }
            Files.move(part, dest.toPath(), StandardCopyOption.ATOMIC_MOVE);
            published = true;
            return new JSONObject().put("path", dest.getAbsolutePath())
                    .put("name", name).put("bytes", dest.length());
        } finally {
            Files.deleteIfExists(part);
            if (!published) Files.deleteIfExists(dest.toPath());
        }
    }

    /**
     * Staging name contract for one dataset import. The shared classifier below
     * and the importer use the same derivation, so checks and production cannot
     * drift on which files are incomplete staging output.
     */
    static Path datasetPart(Path base, File dest) {
        return base.resolve(DATASET_PART_PREFIX + dest.getName() + DATASET_PART_SUFFIX);
    }

    static final String DATASET_PART_PREFIX = ".";
    static final String DATASET_PART_SUFFIX = ".part";
    static final String DATASET_IMPORT_STAGING_PREFIX = ".import-";
    static final String DATASET_INDEX_PREFIX = ".dataset-index-";

    /** Classification of one entry in the private datasets directory. */
    enum DatasetEntryKind { PUBLISHED, INDEX, STAGING, UNEXPECTED }

    /**
     * Persistent offset-index cache written by shared/dataset_stream.rs:
     * `.dataset-index-<pid>-<field_len>-<timestamp_nanos>.bin`. It is a valid
     * long-lived cache file, not incomplete import staging.
     */
    static boolean isDatasetIndexName(String name) {
        if (name == null || !name.startsWith(DATASET_INDEX_PREFIX) || !name.endsWith(".bin")) return false;
        if (name.length() <= DATASET_INDEX_PREFIX.length() + 4) return false;
        String middle = name.substring(DATASET_INDEX_PREFIX.length(), name.length() - 4);
        String[] parts = middle.split("-", -1);
        if (parts.length != 3) return false;
        for (String part : parts) {
            if (part.isEmpty()) return false;
            for (int i = 0; i < part.length(); i++) {
                char c = part.charAt(i);
                if (c < '0' || c > '9') return false;
            }
        }
        return true;
    }

    /**
     * Production partial-publication names: `.<dest>.part` (dataset import and
     * model acquisition) and `.<dest>.part-<uuid>` (atomic local export).
     */
    static boolean isPartStagingName(String name) {
        if (name == null || !name.startsWith(DATASET_PART_PREFIX)) return false;
        if (name.endsWith(DATASET_PART_SUFFIX))
            return name.length() > DATASET_PART_PREFIX.length() + DATASET_PART_SUFFIX.length();
        return name.indexOf(".part-") > DATASET_PART_PREFIX.length();
    }

    /** Import staging directories (`Files.createTempDirectory(base, ".import-")`). */
    static boolean isImportStagingName(String name) {
        return name != null && name.startsWith(DATASET_IMPORT_STAGING_PREFIX);
    }

    /**
     * Classify one datasets-directory entry. A recognised persistent index is
     * accepted; real `.part` / `.import-` staging and unexpected directories or
     * hidden files are reported, never silently ignored.
     */
    static DatasetEntryKind classifyDatasetEntry(File entry) {
        String name = entry.getName();
        if (entry.isDirectory())
            return isImportStagingName(name) ? DatasetEntryKind.STAGING : DatasetEntryKind.UNEXPECTED;
        if (isDatasetIndexName(name)) return DatasetEntryKind.INDEX;
        if (isPartStagingName(name) || isImportStagingName(name)) return DatasetEntryKind.STAGING;
        if (name.startsWith(DATASET_PART_PREFIX)) return DatasetEntryKind.UNEXPECTED;
        return DatasetEntryKind.PUBLISHED;
    }

    /** Staging or unexpected entries that must not survive a cancelled import. */
    static List<File> datasetStagingOrUnexpected(File datasets) {
        List<File> bad = new ArrayList<>();
        File[] entries = datasets == null ? null : datasets.listFiles();
        if (entries == null) return bad;
        Arrays.sort(entries, Comparator.comparing(File::getName));
        for (File entry : entries) {
            DatasetEntryKind kind = classifyDatasetEntry(entry);
            if (kind == DatasetEntryKind.STAGING || kind == DatasetEntryKind.UNEXPECTED) bad.add(entry);
        }
        return bad;
    }

    static List<File> datasetIndexEntries(File datasets) {
        List<File> indexes = new ArrayList<>();
        File[] entries = datasets == null ? null : datasets.listFiles();
        if (entries == null) return indexes;
        Arrays.sort(entries, Comparator.comparing(File::getName));
        for (File entry : entries)
            if (classifyDatasetEntry(entry) == DatasetEntryKind.INDEX) indexes.add(entry);
        return indexes;
    }

    /** Canonical members a portable adapter archive may contain. */
    private static boolean adapterArchiveMember(String name) {
        return name.equals("adapter_config.json") || name.equals("adapter_model.safetensors")
                || name.equals("android.json") || name.equals("adapter_identity.json")
                || name.equals("hierarchos_adapter_optimizer.safetensors") || name.equals("studio.json");
    }

    /** Import an adapter ZIP and validate it against the selected base model. */
    static JSONObject importAdapter(Context app, Uri file, File baseModelDir) throws Exception {
        File base = new File(app.getFilesDir(), "checkpoints");
        Files.createDirectories(base.toPath());
        try (InputStream in = app.getContentResolver().openInputStream(file)) {
            if (in == null) throw new IOException("Cannot read adapter archive");
            return importAdapterArchive(base, in, baseModelDir);
        }
    }

    /**
     * Extraction and validation transaction shared by production import and
     * host-level tests. A rejected archive or semantic mismatch leaves no
     * published checkpoint folder. Validation runs before the atomic move.
     */
    static JSONObject importAdapterArchive(File base, InputStream input, File baseModelDir) throws Exception {
        Files.createDirectories(base.toPath());
        String id = UUID.randomUUID().toString();
        File dest = new File(base, id);
        Path stage = base.toPath().resolve(".adapter-" + id);
        Files.createDirectories(stage);
        int count = 0;
        try {
        try (java.util.zip.ZipInputStream zip = new java.util.zip.ZipInputStream(input)) {
            byte[] buf = new byte[262144];
            java.util.Set<String> seen = new java.util.HashSet<>();
            for (java.util.zip.ZipEntry entry; (entry = zip.getNextEntry()) != null; ) {
                String name = entry.getName();
                // Flat, safe member names only: reject traversal, absolute or
                // nested paths and unexpected members before anything is written.
                if (!safeMemberName(name)) throw new IOException("Unsafe adapter archive member: " + name);
                if (!adapterArchiveMember(name)) throw new IOException("Unexpected adapter archive member: " + name);
                if (entry.isDirectory()) throw new IOException("Unexpected adapter archive directory: " + name);
                if (!seen.add(name) || Files.exists(stage.resolve(name)))
                    throw new IOException("Duplicate adapter entry " + name);
                if (!name.equals("adapter_config.json") && !name.equals("adapter_model.safetensors")
                        && !name.equals("android.json") && !name.equals("adapter_identity.json")) continue;
                if (base.getUsableSpace() <= 8L * MB)
                    throw new IOException("Not enough free storage for this adapter.");
                try (java.io.FileOutputStream out = new java.io.FileOutputStream(stage.resolve(name).toFile())) {
                    for (int n; (n = zip.read(buf)) != -1; ) {
                        if(base.getUsableSpace()<=8L*MB)throw new IOException("Not enough storage for this adapter");
                        out.write(buf,0,n);
                    }
                    out.getFD().sync();
                }
                count++;
            }
        }
        if (!Files.isRegularFile(stage.resolve("adapter_config.json"))
                || !Files.isRegularFile(stage.resolve("adapter_model.safetensors"))) {
            throw new IOException("Adapter archive is missing adapter_config.json or adapter_model.safetensors.");
        }
        if (!Files.isRegularFile(stage.resolve("adapter_identity.json"))
                && !Files.isRegularFile(stage.resolve("android.json"))) {
            throw new IOException("Adapter archive is missing base-model identity metadata (adapter_identity.json or android.json).");
        }
        if (baseModelDir == null)
            throw new IOException("Select an imported base model before importing an adapter.");
        validateAdapterSemantics(stage.toFile(), baseModelDir);
        verifyAdapterNative(stage.toFile(), baseModelDir);
        Files.move(stage, dest.toPath(), StandardCopyOption.ATOMIC_MOVE);
        return new JSONObject().put("path", dest.getAbsolutePath()).put("files", count);
        } finally {deleteTree(stage);}
    }

    /** Read tensor name -> dimensions from a SafeTensors header (no payload load). */
    static java.util.Map<String,int[]> safetensorsShapes(File file) throws IOException {
        java.util.Map<String,int[]> out = new java.util.LinkedHashMap<>();
        try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(file, "r")) {
            long total = raf.length();
            if (total < 10) throw new IOException("SafeTensors file is truncated: " + file.getName());
            byte[] lenBytes = new byte[8];
            raf.readFully(lenBytes);
            long headerBytes = 0;
            for (int i = 7; i >= 0; i--) headerBytes = (headerBytes << 8) | (lenBytes[i] & 0xffL);
            if (headerBytes <= 0 || headerBytes > 64L * 1024 * 1024 || headerBytes + 8 > total)
                throw new IOException("SafeTensors header length is invalid: " + file.getName());
            byte[] header = new byte[(int) headerBytes];
            raf.readFully(header);
            JSONObject map = new JSONObject(new String(header, StandardCharsets.UTF_8));
            java.util.Iterator<String> keys = map.keys();
            while (keys.hasNext()) {
                String name = keys.next();
                if (name.equals("__metadata__")) continue;
                JSONObject entry = map.optJSONObject(name);
                if (entry == null) throw new IOException("SafeTensors tensor entry is invalid: " + name);
                JSONArray dims = entry.optJSONArray("shape");
                if (dims == null) throw new IOException("SafeTensors tensor shape is missing: " + name);
                JSONArray offsets = entry.optJSONArray("data_offsets");
                if (offsets == null || offsets.length() != 2)
                    throw new IOException("SafeTensors tensor offsets are missing: " + name);
                long start = offsets.optLong(0, -1), end = offsets.optLong(1, -1);
                if (start < 0 || end < start || 8 + headerBytes + end > total)
                    throw new IOException("SafeTensors tensor offsets exceed the file: " + name);
                int[] shape = new int[dims.length()];
                for (int i = 0; i < shape.length; i++) shape[i] = dims.getInt(i);
                out.put(name, shape);
            }
        } catch (org.json.JSONException e) {
            throw new IOException("SafeTensors header is invalid: " + e.getMessage(), e);
        }
        if (out.isEmpty()) throw new IOException("SafeTensors file has no tensors: " + file.getName());
        return out;
    }

    /** Load the base package identity recorded by native import validation. */
    static JSONObject basePackage(File baseDir) throws IOException {
        File file = new File(baseDir, "package.json");
        if (!file.isFile() || file.length() == 0 || file.length() > (4 << 20))
            throw new IOException("Base model package metadata is missing. Import the base model again.");
        try {
            JSONObject pkg = new JSONObject(new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8));
            for (String key : new String[]{"architecture", "weights", "config", "tokenizer"})
                if (pkg.optString(key, "").isEmpty())
                    throw new IOException("Base model package metadata is missing " + key + ".");
            return pkg;
        } catch (org.json.JSONException e) {
            throw new IOException("Base model package metadata is invalid: " + e.getMessage(), e);
        }
    }

    /** Read the shapes of a single-file or sharded base SafeTensors package. */
    static java.util.Map<String,int[]> baseModelShapes(File baseDir) throws IOException {
        File single = new File(baseDir, "model.safetensors");
        if (single.isFile()) return safetensorsShapes(single);
        if (!new File(baseDir, "model.safetensors.index.json").isFile())
            throw new IOException("Base model weights are missing. Import the base model again.");
        File[] shards = baseDir.listFiles((dir, name) -> isLocalShardName(name));
        if (shards == null || shards.length == 0)
            throw new IOException("Base model shards are missing. Import the base model again.");
        java.util.Arrays.sort(shards, java.util.Comparator.comparing(File::getName));
        java.util.Map<String,int[]> out = new java.util.LinkedHashMap<>();
        for (File shard : shards) out.putAll(safetensorsShapes(shard));
        return out;
    }

    /** Verify adapter base-model identity metadata against the selected base package. */
    static void validateAdapterIdentity(File adapterDir, JSONObject basePkg) throws IOException {
        File portable = new File(adapterDir, "adapter_identity.json");
        File legacy = new File(adapterDir, "android.json");
        if (portable.isFile()) {
            if (portable.length() == 0 || portable.length() > (1 << 20))
                throw new IOException("Adapter identity metadata is invalid");
            JSONObject identity;
            try {
                identity = new JSONObject(new String(Files.readAllBytes(portable.toPath()), StandardCharsets.UTF_8));
            } catch (org.json.JSONException e) {
                throw new IOException("Adapter identity metadata adapter_identity.json is invalid: " + e.getMessage(), e);
            }
            if (identity.optInt("schema", -1) != 1
                    || !"hierarchos-adapter-identity".equals(identity.optString("kind"))
                    || !"hierarchos-peft-lora-v1".equals(identity.optString("format")))
                throw new IOException("Adapter identity metadata has an unsupported format");
            JSONObject base = identity.optJSONObject("base");
            if (base == null) throw new IOException("Adapter identity metadata is missing the base-model identity");
            for (String key : new String[]{"architecture", "weights", "config", "tokenizer"})
                if (!base.optString(key, "").equals(basePkg.optString(key, "")))
                    throw new IOException("Adapter was trained against a different base model.");
            String pkgTc = basePkg.optString("tokenizerConfig", "");
            Object rawTc = base.opt("tokenizerConfig");
            String adapterTc = rawTc instanceof String ? (String) rawTc : null;
            if (!java.util.Objects.equals(adapterTc, pkgTc.isEmpty() ? null : pkgTc))
                throw new IOException("Adapter was trained against a different base model.");
            return;
        }
        if (legacy.isFile()) {
            if (legacy.length() == 0 || legacy.length() > (4 << 20))
                throw new IOException("Adapter identity metadata is invalid");
            JSONObject prior;
            try {
                prior = new JSONObject(new String(Files.readAllBytes(legacy.toPath()), StandardCharsets.UTF_8));
            } catch (org.json.JSONException e) {
                throw new IOException("Adapter identity metadata android.json is invalid: " + e.getMessage(), e);
            }
            JSONObject pkg = prior.optJSONObject("package");
            if (pkg == null) throw new IOException("Adapter identity metadata is missing its package identity");
            for (String key : new String[]{"weights", "config", "tokenizer"})
                if (!pkg.optString(key, "").equals(basePkg.optString(key, "")))
                    throw new IOException("Adapter was trained against a different base model.");
            if (pkg.has("architecture") && !pkg.optString("architecture").equals(basePkg.optString("architecture")))
                throw new IOException("Adapter was trained against a different base model.");
            String pkgTc = basePkg.optString("tokenizerConfig", "");
            String legacyTc = pkg.optString("tokenizerConfig", "");
            boolean tokenizerConfigMatches = pkgTc.isEmpty() ? legacyTc.isEmpty() : pkgTc.equals(legacyTc);
            if (!tokenizerConfigMatches)
                throw new IOException("Adapter was trained against a different base model.");
            return;
        }
        throw new IOException("Adapter identity metadata (adapter_identity.json or android.json) is missing. Import a checkpoint ZIP exported by Android Studio or Desktop Studio.");
    }

    /**
     * Full native identity verification of a staged adapter before atomic
     * publication. Host JVM tests disable only this native call because the
     * Android arm64 library cannot load on the host; the Java transaction
     * checks above still run.
     */
    static boolean nativeAdapterVerification = true;
    static void verifyAdapterNative(File adapterDir, File baseModelDir) throws Exception {
        if (!nativeAdapterVerification) return;
        JSONObject pkg = basePackage(baseModelDir);
        JSONObject base = new JSONObject().put("architecture", pkg.getString("architecture"))
            .put("weights", pkg.getString("weights")).put("config", pkg.getString("config"))
            .put("tokenizer", pkg.getString("tokenizer"));
        if (pkg.has("tokenizerConfig") && !pkg.optString("tokenizerConfig", "").isEmpty())
            base.put("tokenizerConfig", pkg.getString("tokenizerConfig"));
        Native.checked(new JSONObject().put("op", "adapter_check")
            .put("adapter", adapterDir.getAbsolutePath()).put("package", base));
    }

    /**
     * Validate an adapter's tensor inventory against its configuration and the
     * selected base model package before it can become the active adapter.
     * Rejects unsupported/unexpected tensors, missing paired tensors, wrong
     * rank, target modules absent from the base architecture and shape
     * mismatches without building a GPU graph. Supports single-file and
     * sharded base packages and verifies the recorded base-model identity.
     */
    static void validateAdapterSemantics(File adapterDir, File baseDir) throws IOException {
        validateAdapterIdentity(adapterDir, basePackage(baseDir));
        try {
            File cfgFile = new File(adapterDir, "adapter_config.json");
            byte[] cfgBytes = Files.readAllBytes(cfgFile.toPath());
            if (cfgBytes.length > (4 << 20)) throw new IOException("adapter_config.json is too large");
            JSONObject cfg = new JSONObject(new String(cfgBytes, StandardCharsets.UTF_8));
            int rank = cfg.optInt("r", -1);
            if (rank < 1 || rank > 1024) throw new IOException("Adapter config has an invalid rank r");
            ArrayList<String> targets = new ArrayList<>();
            Object rawTargets = cfg.opt("target_modules");
            boolean allLinear = false;
            if (rawTargets instanceof JSONArray arr) {
                for (int i = 0; i < arr.length(); i++) targets.add(arr.getString(i));
            } else if (rawTargets instanceof String one) {
                if (one.equals("all-linear")) allLinear = true;
                else targets.add(one);
            } else throw new IOException("adapter_config.json is missing target_modules");
            if (targets.isEmpty() && !allLinear) throw new IOException("adapter_config.json has no target modules");
            java.util.Map<String,int[]> base = baseModelShapes(baseDir);
            java.util.Map<String,int[]> tensors = safetensorsShapes(new File(adapterDir, "adapter_model.safetensors"));
            java.util.TreeMap<String,int[]> a = new java.util.TreeMap<>();
            java.util.TreeMap<String,int[]> b = new java.util.TreeMap<>();
            java.util.Set<String> seenModules = new java.util.HashSet<>();
            for (java.util.Map.Entry<String,int[]> e : tensors.entrySet()) {
                String name = e.getKey();
                boolean isA = name.endsWith(".lora_A.weight"), isB = name.endsWith(".lora_B.weight");
                if (!isA && !isB)
                    throw new IOException("Adapter contains an unexpected tensor: " + name);
                String prefix = name.substring(0, name.length() - (isA ? ".lora_A.weight".length() : ".lora_B.weight".length()));
                String module = prefix.contains(".") ? prefix.substring(prefix.lastIndexOf('.') + 1) : prefix;
                if (!allLinear && !targets.contains(module))
                    throw new IOException("Adapter tensor target module is not in target_modules: " + module);
                seenModules.add(module);
                (isA ? a : b).put(prefix, e.getValue());
            }
            if (!allLinear) for (String t : targets)
                if (!seenModules.contains(t))
                    throw new IOException("Adapter is missing tensors for target module: " + t);
            java.util.TreeSet<String> prefixes = new java.util.TreeSet<>();
            prefixes.addAll(a.keySet()); prefixes.addAll(b.keySet());
            for (String prefix : prefixes) {
                int[] sa = a.get(prefix), sb = b.get(prefix);
                if (sa == null) throw new IOException("Adapter is missing tensor: " + prefix + ".lora_A.weight");
                if (sb == null) throw new IOException("Adapter is missing tensor: " + prefix + ".lora_B.weight");
                if (sa.length != 2 || sb.length != 2)
                    throw new IOException("Adapter LoRA tensor rank is invalid: " + prefix);
                if (sa[0] != rank || sb[1] != rank)
                    throw new IOException("Adapter LoRA rank mismatch for " + prefix + ": r=" + rank
                        + " tensors A=" + java.util.Arrays.toString(sa) + " B=" + java.util.Arrays.toString(sb));
                // PEFT exports wrap the causal LM as base_model.model.<hf-key>, so a
                // Llama key appears as base_model.model.model.layers.N... Strip the
                // PEFT wrapper and redundant leading model. segments until the base
                // safetensors key matches.
                String basePrefix = prefix;
                int[] weight = null;
                for (int depth = 0; depth < 6 && weight == null; depth++) {
                    weight = base.get(basePrefix + ".weight");
                    if (weight != null) break;
                    if (basePrefix.startsWith("base_model.")) {
                        basePrefix = basePrefix.substring("base_model.".length());
                    } else if (basePrefix.startsWith("model.")) {
                        basePrefix = basePrefix.substring("model.".length());
                    } else break;
                }
                if (weight == null || weight.length != 2)
                    throw new IOException("Adapter target module is not present in the base model architecture: " + prefix);
                if (sb[0] != weight[0] || sa[1] != weight[1])
                    throw new IOException("Adapter tensor shape does not match the base weight for " + prefix
                        + ": adapter A=" + java.util.Arrays.toString(sa) + " B=" + java.util.Arrays.toString(sb)
                        + " base=" + java.util.Arrays.toString(weight));
            }
        } catch (org.json.JSONException e) {
            throw new IOException("Adapter configuration is invalid: " + e.getMessage(), e);
        }
    }

    static File importFull(Context app,Uri file,JSONObject model) throws Exception {
        Path base=new File(app.getFilesDir(),"checkpoints").toPath();
        Files.createDirectories(base);
        Path stage=Files.createTempDirectory(base,".full-");
        Path dest=base.resolve(UUID.randomUUID().toString());
        try {
            try(java.util.zip.ZipInputStream zip=new java.util.zip.ZipInputStream(app.getContentResolver().openInputStream(file))){
                if(zip==null)throw new IOException("Cannot read checkpoint archive");
                byte[] buf=new byte[262144];
                for(java.util.zip.ZipEntry e;(e=zip.getNextEntry())!=null;){
                    String name=e.getName();
                    // Flat names only: no directories, traversal, absolute paths
                    // or drive letters. The backend archive contract decides
                    // which flat members are permitted and required.
                    if(e.isDirectory() || !safeMemberName(name))
                        throw new IOException("Unexpected checkpoint member: "+name);
                    // Reject duplicate members explicitly; the ZIP stream reader
                    // would otherwise fail with a raw file-exists error.
                    Path member=stage.resolve(name);
                    if(Files.exists(member,LinkOption.NOFOLLOW_LINKS))
                        throw new IOException("Duplicate checkpoint member: "+name);
                    try(java.io.OutputStream out=Files.newOutputStream(member,java.nio.file.StandardOpenOption.CREATE_NEW)){
                        for(int n;(n=zip.read(buf))!=-1;){
                            if(base.toFile().getUsableSpace()<=8L*MB)throw new IOException("Not enough storage for checkpoint");
                            out.write(buf,0,n);
                        }
                    }
                }
            }
            // Authoritative member contract, digest verification and base
            // identity check live in the shared backend archive validator.
            // Desktop Studio consumes the same contract.
            JSONObject check=new JSONObject().put("op","checkpoint_archive")
                .put("model",stage.toString()).put("package",model).put("verify",true);
            Native.checked(check);
            Files.move(stage,dest,StandardCopyOption.ATOMIC_MOVE);
            return dest.toFile();
        } finally {deleteTree(stage);}
    }

    private static boolean safeMemberName(String name) {
        if(name==null || name.isEmpty() || name.length()>255)return false;
        if(name.equals(".") || name.equals("..") || name.startsWith("."))return false;
        for(int i=0;i<name.length();i++){
            char c=name.charAt(i);
            if(c=='/' || c=='\\' || c==':' || c==0 || Character.isISOControl(c))return false;
        }
        return true;
    }

    private static JSONObject publishReceipt(long bytes,String digest,boolean verified,String verification,
            boolean created,boolean atomic,String destination) throws IOException {
        try{
            return new JSONObject().put("bytes",bytes).put("sha256",digest).put("verified",verified)
                .put("verification",verification).put("created",created).put("atomic",atomic)
                .put("destination",destination);
        }catch(org.json.JSONException e){throw new IOException("Receipt encoding failed",e);}
    }

    private static String sha256(Path file) throws IOException {
        java.security.MessageDigest digest;
        try{digest=java.security.MessageDigest.getInstance("SHA-256");}
        catch(java.security.NoSuchAlgorithmException e){throw new IOException("SHA-256 unavailable",e);}
        try(java.io.InputStream in=Files.newInputStream(file)){
            byte[] buf=new byte[65536];
            for(int n;(n=in.read(buf))!=-1;)digest.update(buf,0,n);
        }
        StringBuilder out=new StringBuilder();
        for(byte b:digest.digest())out.append(String.format("%02x",b));
        return out.toString();
    }

    static void deleteTree(Path root) {
        try (java.util.stream.Stream<Path> tree = Files.walk(root)) {
            tree.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                try { Files.deleteIfExists(p); } catch (IOException ignored) {}
            });
        } catch (IOException ignored) {}
    }

    /**
     * Primitives for streaming a staged archive into a document-provider
     * destination. Production uses {@link ContentTarget}. The checks build
     * substitutes a fault-injecting implementation so the publication
     * algorithm below is exercised against write, close and verification
     * failures on a physical device without shipping test code.
     */
    interface StreamTarget {
        /** Existing document size, or -1 when the destination is absent or its size is unknown. */
        long existingSize() throws IOException;
        OutputStream open() throws IOException;
        /** Re-open the destination for verification, or null when the provider cannot. */
        InputStream read() throws IOException;
        /** Delete the document created by this export; true when it no longer exists. */
        boolean delete();
        String describe();
    }

    /** Content-provider destination through Android's Storage Access Framework. */
    private static StreamTarget contentTarget(Context app,Uri target){
        android.content.ContentResolver resolver=app.getContentResolver();
        return new StreamTarget(){
            public long existingSize(){
                // Query the provider first; a freshly created CREATE_DOCUMENT
                // placeholder is zero bytes and carries no user data.
                try(Cursor c=resolver.query(target,new String[]{OpenableColumns.SIZE},null,null,null)){
                    if(c!=null && c.moveToFirst()){
                        int i=c.getColumnIndex(OpenableColumns.SIZE);
                        if(i>=0 && !c.isNull(i))return c.getLong(i);
                        return 0;
                    }
                }catch(Exception ignored){}
                // Some providers do not answer SIZE; a readable document is
                // treated as existing user data so it is never overwritten.
                try(InputStream probe=resolver.openInputStream(target)){
                    if(probe==null)return -1;
                    // Any readable byte means existing user data; empty means safe.
                    return probe.read()<0?0:1;
                }catch(Exception ignored){}
                return -1;
            }
            public OutputStream open() throws IOException{
                OutputStream out=resolver.openOutputStream(target,"w");
                if(out==null)throw new IOException("The destination provider did not open the file for writing");
                return out;
            }
            public InputStream read(){
                try{return resolver.openInputStream(target);}catch(Exception ignored){return null;}
            }
            public boolean delete(){
                try{
                    if(android.provider.DocumentsContract.deleteDocument(resolver,target))return true;
                }catch(Exception ignored){}
                try{return resolver.delete(target,null,null)>0;}catch(Exception ignored){return false;}
            }
            public String describe(){return target.toString();}
        };
    }

    /**
     * Publish a validated checkpoint archive. The ZIP is built and verified in
     * private cache storage first. Local file destinations then publish with an
     * atomic same-folder rename so an existing valid artifact is replaced only
     * on success. Document-provider destinations cannot rename atomically, so
     * Studio refuses to overwrite non-empty documents, publishes into a new or
     * empty document, cleans up an incomplete document when the provider
     * permits deletion, re-reads the result for verification where supported,
     * and reports incomplete publication explicitly.
     */
    static JSONObject export(Context app,File folder,Uri target) throws IOException {
        return export(app,folder,target,()->false);
    }

    static JSONObject export(Context app,File folder,Uri target,
            java.util.function.BooleanSupplier cancelled) throws IOException {
        JSONObject receipt=stageAndPublish(app,folder,target,cancelled);
        return receipt;
    }

    private static JSONObject stageAndPublish(Context app,File folder,Uri target,
            java.util.function.BooleanSupplier cancelled) throws IOException {
        Path root=folder.toPath();
        ArrayList<String> names=new ArrayList<>();
        if(Files.isRegularFile(root.resolve("hierarchos_full_training.json"),LinkOption.NOFOLLOW_LINKS)){
            // Authoritative full-checkpoint member set from the backend. A
            // corrupt checkpoint fails here and never exports a partial ZIP.
            // Live Android checkpoints keep package copies and android.json
            // beside the archive members; those local sidecars are local-only
            // and are never packed into the portable archive.
            try{
                JSONObject archive=Native.checked(new JSONObject().put("op","checkpoint_archive")
                    .put("model",folder.getAbsolutePath()).put("verify",true).put("strict",false));
                org.json.JSONArray members=archive.getJSONArray("members");
                for(int i=0;i<members.length();i++)names.add(members.getJSONObject(i).getString("name"));
            }catch(IOException e){throw e;}
            catch(Exception e){throw new IOException("Checkpoint export failed: "+e.getMessage(),e);}
        }else{
            for(String name:new String[]{"adapter_config.json","adapter_model.safetensors","adapter_identity.json","android.json"})
                if(Files.isRegularFile(root.resolve(name),LinkOption.NOFOLLOW_LINKS))names.add(name);
        }
        if(names.isEmpty())throw new IOException("Checkpoint is empty");
        // Stage the complete archive in the private cache first, verify that it
        // re-opens with the expected members, then publish it once.
        java.nio.file.Path stage=Files.createTempFile(app.getCacheDir().toPath(),".export-",".zip");
        try{
            try(OutputStream out=Files.newOutputStream(stage);
                java.util.zip.ZipOutputStream zip=new java.util.zip.ZipOutputStream(out)){
                for(String name:names){
                    Path p=root.resolve(name);
                    if(!safeMemberName(name) || !Files.isRegularFile(p,LinkOption.NOFOLLOW_LINKS))
                        throw new IOException("Missing checkpoint member "+name);
                    zip.putNextEntry(new java.util.zip.ZipEntry(name));
                    Files.copy(p,zip);
                    zip.closeEntry();
                }
            }
            verifyStaged(stage,names);
            String digest=sha256(stage);
            long bytes=Files.size(stage);
            if("file".equalsIgnoreCase(target.getScheme())){
                File file=new File(target.getPath());
                return publishLocal(stage,file,digest,bytes,cancelled);
            }
            return publishStreamed(stage,bytes,digest,contentTarget(app,target),cancelled);
        }finally{
            try{Files.deleteIfExists(stage);}catch(IOException ignored){}
        }
    }

    /** Re-open the staged archive and check that it carries every expected member once. */
    private static void verifyStaged(Path stage,List<String> names) throws IOException {
        try(java.util.zip.ZipFile zip=new java.util.zip.ZipFile(stage.toFile())){
            Set<String> found=new HashSet<>();
            java.util.Enumeration<? extends java.util.zip.ZipEntry> entries=zip.entries();
            while(entries.hasMoreElements()){
                java.util.zip.ZipEntry entry=entries.nextElement();
                if(entry.isDirectory() || !found.add(entry.getName()))
                    throw new IOException("Staged checkpoint archive has an invalid or duplicate member "+entry.getName());
                try(InputStream in=zip.getInputStream(entry)){
                    byte[] buf=new byte[65536];
                    while(in.read(buf)!=-1){}
                }
            }
            if(!found.equals(new HashSet<>(names)))
                throw new IOException("Staged checkpoint archive member set does not match the checkpoint contract");
        }
    }

    /** Atomic same-folder publication for local file destinations. */
    private static JSONObject publishLocal(Path stage,File destFile,String digest,long bytes,
            java.util.function.BooleanSupplier cancelled) throws IOException {
        Path dest=destFile.toPath().toAbsolutePath();
        Path parent=dest.getParent();
        if(parent==null)throw new IOException("Choose a checkpoint archive path");
        if(!Files.isDirectory(parent))throw new IOException("Destination folder does not exist: "+parent);
        Path temp=parent.resolve("."+dest.getFileName()+".part-"+UUID.randomUUID());
        boolean moved=false;
        try{
            try(OutputStream out=Files.newOutputStream(temp)){
                copyStaged(stage,out,bytes,cancelled,"export");
                out.flush();
            }
            if(Files.size(temp)!=bytes)
                throw new IOException("Staged copy size mismatch before publication");
            try{
                Files.move(temp,dest,StandardCopyOption.ATOMIC_MOVE,StandardCopyOption.REPLACE_EXISTING);
                moved=true;
            }catch(IOException e){
                throw new IOException("Destination publish failed: "+e.getMessage(),e);
            }
            String written=sha256(dest);
            if(!written.equals(digest)){
                // The rename was atomic, but the published bytes are wrong.
                // Never report success for a damaged artifact.
                throw new IOException("Published checkpoint archive failed verification");
            }
            return publishReceipt(bytes,digest,true,"atomic same-folder rename; read-back SHA-256 verified",
                true,true,dest.toString());
        }finally{
            try{Files.deleteIfExists(temp);}catch(IOException ignored){}
            if(!moved)try{Files.deleteIfExists(temp);}catch(IOException ignored){}
        }
    }

    private static void copyStaged(Path stage,OutputStream out,long bytes,
            java.util.function.BooleanSupplier cancelled,String operation) throws IOException {
        long copied=0;
        try(InputStream in=Files.newInputStream(stage)){
            byte[] buf=new byte[262144];
            for(int n;(n=in.read(buf))!=-1;){
                if(cancelled.getAsBoolean())
                    throw Native.cancelled("Job stopped at a safe boundary · "+operation+" cancelled before completion");
                out.write(buf,0,n);
                copied+=n;
            }
        }
        if(copied!=bytes)throw new IOException("Short copy: wrote "+copied+" of "+bytes+" bytes");
    }

    /**
     * Stream into a document-provider destination and verify it. A failure
     * after opening the destination never reports success: a newly created
     * document is deleted when the provider allows it, and the error names the
     * failed operation and whether an incomplete document remains.
     */
    static JSONObject publishStreamed(Path stage,long bytes,String digest,StreamTarget target,
            java.util.function.BooleanSupplier cancelled) throws IOException {
        long prior=target.existingSize();
        if(prior>0)
            throw new IOException("The selected destination already contains data ("+prior+
                " bytes). Choose a new file name so the existing file is preserved; nothing was written.");
        boolean cleanupSafe=prior<=0;
        boolean opened=false;
        String failed=null;
        try{
            OutputStream out=target.open();
            opened=true;
            try{
                copyStaged(stage,out,bytes,cancelled,"checkpoint export");
                out.flush();
            }finally{
                out.close();
            }
        }catch(Throwable failure){
            boolean cancelledNow=Native.isCancelled(failure);
            String cleanup;
            if(cleanupSafe && opened){
                cleanup=target.delete()
                    ? "the incomplete document was removed"
                    : "the provider did not allow removing the incomplete document; delete "+target.describe()+" manually";
            }else if(cleanupSafe && !opened){
                cleanup="the destination was not opened";
            }else{
                cleanup="the existing destination was not changed";
            }
            String detail=failure.getMessage()==null?failure.toString():failure.getMessage();
            if(cancelledNow)
                throw Native.cancelled("Job stopped at a safe boundary · checkpoint export cancelled; "+cleanup+" ("+detail+")",failure);
            throw new IOException("Incomplete checkpoint publication: "+detail+". Original checkpoint is unchanged; "+cleanup+".",failure);
        }
        // The destination stream is closed. Verify the published size and, where
        // the provider can re-open the document, the complete SHA-256 digest.
        boolean verified=false;
        String verifyNote;
        try{
            long size=target.existingSize();
            if(size>=0 && size!=bytes)throw new IOException("Published size "+size+" does not match staged size "+bytes);
            InputStream check=target.read();
            if(check==null){
                verifyNote="provider does not support read-back verification";
            }else{
                try(InputStream in=check){
                    java.security.MessageDigest md=java.security.MessageDigest.getInstance("SHA-256");
                    byte[] buf=new byte[262144];
                    long total=0;
                    for(int n;(n=in.read(buf))!=-1;){md.update(buf,0,n);total+=n;}
                    String actual=hex(md.digest());
                    if(total!=bytes || !actual.equals(digest))
                        throw new IOException("Published archive failed SHA-256 verification ("+total+" bytes)");
                    verified=true;
                    verifyNote="read-back SHA-256 verified";
                }
            }
        }catch(Exception failure){
            String detail=failure.getMessage()==null?failure.toString():failure.getMessage();
            String cleanup=cleanupSafe && target.delete()
                ? "the incomplete document was removed"
                : (cleanupSafe
                    ? "the provider did not allow removing the incomplete document; delete "+target.describe()+" manually"
                    : "the existing destination was not changed");
            throw new IOException("Checkpoint publication failed verification: "+detail+"; "+cleanup+". Original checkpoint is unchanged.",failure);
        }
        return publishReceipt(bytes,digest,verified,verifyNote,cleanupSafe,false,target.describe());
    }

    private static String hex(byte[] bytes){
        StringBuilder out=new StringBuilder();
        for(byte b:bytes)out.append(String.format("%02x",b));
        return out.toString();
    }

    /**
     * Flat SafeTensors shard name accepted for a local sharded package. Only
     * Studio accepts sharded layouts; the shared native shard admission
     * (`inspect_sharded_package`) remains the authoritative check for the
     * index, complete shard inventory, tensor mapping and payload digests.
     */
    static final int SHARD_NAME_LIMIT = 128;
    static boolean isLocalShardName(String name) {
        if (name == null || name.equals("model.safetensors") || !name.endsWith(".safetensors")) return false;
        if (name.length() > SHARD_NAME_LIMIT) return false;
        for (int i = 0; i < name.length(); i++) {
            char c = name.charAt(i);
            boolean ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
            if (!ok) return false;
        }
        return true;
    }

    static JSONObject importFiles(Context app, List<Uri> uris, java.util.function.Consumer<String> progress) throws Exception {
        boolean studio=RuntimeState.STUDIO;
        if (studio ? uris.size()<3 : uris.size()!=3)
            throw new IOException("Choose the weights or shard index with its shards, one config, tokenizer and optional tokenizer_config.json together.");
        File base = new File(app.getFilesDir(),"models");
        Files.createDirectories(base.toPath());
        if (!RuntimeState.STUDIO && base.getUsableSpace()<128L*MB) throw new IOException("Free at least 128 MiB to import.");
        Path stage = Files.createTempDirectory(base.toPath(),".import-");
        try {
            Set<String> seen=new HashSet<>();
            for (Uri uri:uris) {
                String key;
                try (Cursor c=app.getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)) {
                    if (c==null || !c.moveToFirst()) throw new IOException("The provider did not return a filename.");
                    key=c.getString(0);
                }
                boolean shard=studio && isLocalShardName(key);
                boolean index=studio && "model.safetensors.index.json".equals(key);
                if (!shard && !index && (key==null || !LIMITS.containsKey(key)
                        || (key.equals("tokenizer_config.json") && !studio)))
                    throw new IOException("Unexpected package file: "+key+". Choose model.safetensors (or model.safetensors.index.json with its .safetensors shards), tokenizer.json, config.json and optional tokenizer_config.json.");
                if (!seen.add(key)) throw new IOException("Choose each package file once.");
                progress.accept("Copying "+key);
                boolean weights=(studio && key.equals("model.safetensors")) || shard;
                Path dest=stage.resolve(key);
                try (InputStream in=app.getContentResolver().openInputStream(uri);
                     OutputStream out=Files.newOutputStream(dest, StandardOpenOption.CREATE_NEW)) {
                    if (in==null) throw new IOException("Cannot read "+key);
                    byte[] buf=new byte[65536];
                    long total=0,checked=0;
                    for (int n;(n=in.read(buf))!=-1;) {
                        total+=n;
                        if(weights && total>=checked) {
                            if(base.getUsableSpace()<=8L*MB) throw new IOException("Not enough free storage for this checkpoint.");
                            progress.accept("Importing weights · "+(total/MB)+" MiB");
                            checked=total+8L*MB;
                        }
                        if (!weights) {
                            long limitMb = index ? 64L : LIMITS.get(key);
                            if (total > limitMb * MB) throw new IOException(key+" exceeds the local size limit.");
                        }
                        out.write(buf,0,n);
                    }
                }
            }
            boolean single=seen.contains("model.safetensors");
            boolean sharded=seen.contains("model.safetensors.index.json");
            long shards=seen.stream().filter(Library::isLocalShardName).count();
            if (single && sharded)
                throw new IOException("Choose either model.safetensors or a sharded package, not both.");
            if (!seen.contains("tokenizer.json")
                    || (seen.contains("config.json") == seen.contains("hierarchos_rust_config.json")))
                throw new IOException("Choose the weights, one config and tokenizer together.");
            if (!single && !sharded)
                throw new IOException("Choose model.safetensors or model.safetensors.index.json with its shards together.");
            if (sharded && shards==0)
                throw new IOException("Choose the sharded package's .safetensors shard files together with model.safetensors.index.json.");
            if (!sharded && shards>0)
                throw new IOException("Shard files require model.safetensors.index.json; unexpected shard.");
            progress.accept("Checking tensors and tokenizer…");
            // Authoritative admission: single-file or the shared shard index
            // inventory, every cross-shard tensor mapping and payload digest.
            JSONObject meta=Native.checked(new JSONObject().put("op","validate").put("model",stage.toString()));
            String id=meta.getString("weights")+"-"+meta.getString("config")+"-"+meta.getString("tokenizer");
            // Android limits a path component to 255 bytes. Three 64-hex digests
            // plus two separators already use 194 bytes, so a fourth digest is
            // folded to its leading 128 bits for the folder name; the full
            // tokenizerConfig digest remains in package.json and is verified
            // against the package on every reuse.
            if (meta.has("tokenizerConfig")) id+="-"+meta.getString("tokenizerConfig").substring(0,32);
            Path target=base.toPath().resolve(id);
            meta.put("id",id);
            RuntimeState.hintDisplayName(meta,stage.resolve("config.json"));
            if (Files.exists(target)) {
                JSONObject prior=Native.checked(new JSONObject().put("op","validate").put("model",target.toString()));
                for (String key:new String[]{"weights","config","tokenizer"})
                    if (!prior.getString(key).equals(meta.getString(key))) throw new IOException("Stored package integrity failure.");
                if (prior.has("tokenizerConfig")!=meta.has("tokenizerConfig")
                        || (meta.has("tokenizerConfig") && !prior.getString("tokenizerConfig").equals(meta.getString("tokenizerConfig"))))
                    throw new IOException("Stored package chat metadata mismatch.");
            } else {
                Files.write(stage.resolve("package.json"),meta.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8),StandardOpenOption.CREATE_NEW);
                Files.move(stage,target,StandardCopyOption.ATOMIC_MOVE);
            }
            return meta;
        } finally {
            // Remove only the private staging directory created by this import.
            // Existing packages are immutable and never touched.
            deleteTree(stage);
        }
    }

    // ---- User-selected SafeTensors output folder (LXXXIV Phase 6) --------

    /**
     * Canonical member list for a checkpoint folder. Adapter checkpoints keep
     * the standard PEFT files (adapter_model.safetensors, adapter_config.json),
     * identity metadata and the optimizer state. Full checkpoints use the
     * authoritative backend member set (checkpoint_archive) so a corrupt
     * checkpoint fails here and never exports partial weights.
     */
    static List<String> exportMembers(File folder) throws IOException {
        Path root=folder.toPath();
        ArrayList<String> names=new ArrayList<>();
        if(Files.isRegularFile(root.resolve("hierarchos_full_training.json"),LinkOption.NOFOLLOW_LINKS)){
            try{
                JSONObject archive=Native.checked(new JSONObject().put("op","checkpoint_archive")
                    .put("model",folder.getAbsolutePath()).put("verify",true).put("strict",false));
                org.json.JSONArray members=archive.getJSONArray("members");
                for(int i=0;i<members.length();i++)names.add(members.getJSONObject(i).getString("name"));
            }catch(IOException e){throw e;}
            catch(Exception e){throw new IOException("Checkpoint export failed: "+e.getMessage(),e);}
        }else{
            for(String name:new String[]{"adapter_config.json","adapter_model.safetensors",
                    "adapter_identity.json","android.json","hierarchos_adapter_optimizer.safetensors"})
                if(Files.isRegularFile(root.resolve(name),LinkOption.NOFOLLOW_LINKS))names.add(name);
        }
        if(names.isEmpty())throw new IOException("Checkpoint is empty");
        return names;
    }

    /**
     * Export a checkpoint folder to a user-chosen Storage Access Framework tree.
     *
     * The export always creates a fresh subfolder, so existing user models are
     * never overwritten. Each file is first written under a temporary provider
     * name, read back and digest-verified, then renamed to its final name when
     * the provider supports rename (otherwise the temporary file is removed and
     * the file is written once under its final name; the receipt records
     * atomic=false). A failure removes the new subfolder on a best-effort basis
     * and leaves the private checkpoint untouched.
     */
    static JSONObject exportToTree(Context app,File folder,Uri treeUri,
            java.util.function.BooleanSupplier cancelled,File baseDir) throws IOException {
        return exportToTree(app,folder,treeUri,cancelled,baseDir,text->{});
    }

    static JSONObject exportToTree(Context app,File folder,Uri treeUri,
            java.util.function.BooleanSupplier cancelled,File baseDir,
            java.util.function.Consumer<String> progress) throws IOException {
        if(progress==null)progress=text->{};
        android.content.ContentResolver resolver=app.getContentResolver();
        String treeId;
        try{treeId=android.provider.DocumentsContract.getTreeDocumentId(treeUri);}
        catch(Exception e){throw new IOException("Output folder access is unavailable. Choose the folder again.");}
        Uri parent=android.provider.DocumentsContract.buildDocumentUriUsingTree(treeUri,treeId);
        boolean persisted=false;
        try{
            for(android.content.UriPermission p:resolver.getPersistedUriPermissions())
                if(p.getUri().equals(treeUri) && p.isWritePermission())persisted=true;
        }catch(Exception ignored){}
        String stamp=new java.text.SimpleDateFormat("yyyyMMdd-HHmmss",Locale.ROOT).format(new Date());
        String leaf=folder.getName();
        String baseName="Hierarchos-"+(leaf.length()>8?leaf.substring(0,8):leaf)+"-"+stamp;
        Uri directory=null;
        String dirName="";
        for(int attempt=1;attempt<=20 && directory==null;attempt++){
            String candidate=attempt==1?baseName:baseName+"-"+attempt;
            try{
                directory=android.provider.DocumentsContract.createDocument(resolver,parent,
                    android.provider.DocumentsContract.Document.MIME_TYPE_DIR,candidate);
                dirName=candidate;
            }catch(IOException ignored){}
        }
        if(directory==null)throw new IOException("Could not create an output folder. Grant write access or choose another folder.");
        progress.accept("Preparing export · "+dirName);
        ArrayList<JSONObject> written=new ArrayList<>();
        boolean atomic=true;
        try{
            List<String> names=exportMembers(folder);
            Path root=folder.toPath();
            boolean full=names.contains("hierarchos_full_training.json");
            // A full checkpoint folder also holds the Hugging Face package
            // written at training publication (`export_hf_package`):
            // model.safetensors with standard tensor names, shapes and tied
            // embedding semantics, weights only. It is a local sidecar that is
            // not part of the native checkpoint archive manifest. The archive
            // members (native shards with weight and AdamW moment tensors) are
            // internal checkpoint state and travel only in the portable
            // hierarchos-checkpoint.zip; they are never presented as portable
            // model weights.
            Path portable=root.resolve("model.safetensors");
            boolean portableHf=full && !names.contains("model.safetensors")
                && Files.isRegularFile(portable,LinkOption.NOFOLLOW_LINKS);
            if(!portableHf){
                for(String name:names){
                    if(cancelled.getAsBoolean())throw Native.cancelled("Export cancelled");
                    Path source=root.resolve(name);
                    if(!safeMemberName(name) || !Files.isRegularFile(source,LinkOption.NOFOLLOW_LINKS))
                        throw new IOException("Missing checkpoint member "+name);
                    JSONObject entry=writeTreeFile(resolver,directory,name,source,cancelled,progress);
                    if(!entry.optBoolean("atomic",true))atomic=false;
                    written.add(entry);
                }
            }
            if(full){
                // Folder export is a standard model package: copy the base
                // model's config/tokenizer metadata. The portable ZIP keeps
                // the exact native checkpoint member names for exact resume.
                if(baseDir!=null && baseDir.isDirectory()){
                    for(String extra:new String[]{"config.json","hierarchos_rust_config.json",
                            "tokenizer.json","tokenizer_config.json"}){
                        if(names.contains(extra))continue;
                        Path p=baseDir.toPath().resolve(extra);
                        if(Files.isRegularFile(p,LinkOption.NOFOLLOW_LINKS)){
                            JSONObject entry=writeTreeFile(resolver,directory,extra,p,cancelled,progress);
                            if(!entry.optBoolean("atomic",true))atomic=false;
                            tagRole(entry,"modelMetadata");
                            written.add(entry);
                        }
                    }
                }
                if(portableHf){
                    if(cancelled.getAsBoolean())throw Native.cancelled("Export cancelled");
                    JSONObject entry=writeTreeFile(resolver,directory,"model.safetensors",portable,cancelled,progress);
                    if(!entry.optBoolean("atomic",true))atomic=false;
                    tagRole(entry,"modelWeights");
                    written.add(entry);
                }else if(!names.contains("model.safetensors") && names.contains("model-00001-of-00001.safetensors")){
                    // Legacy checkpoint without an HF sidecar: keep the former
                    // single-shard copy for compatibility.
                    JSONObject entry=writeTreeFile(resolver,directory,"model.safetensors",
                        root.resolve("model-00001-of-00001.safetensors"),cancelled,progress);
                    if(!entry.optBoolean("atomic",true))atomic=false;
                    tagRole(entry,"legacyNativeCheckpointWeights");
                    written.add(entry);
                }
                Path zip=stagePortableZip(app,folder,names,progress);
                try{
                    JSONObject entry=writeTreeFile(resolver,directory,"hierarchos-checkpoint.zip",zip,cancelled,progress);
                    if(!entry.optBoolean("atomic",true))atomic=false;
                    tagRole(entry,"nativeCheckpointArchive");
                    written.add(entry);
                }finally{try{Files.deleteIfExists(zip);}catch(IOException ignored){}}
            }
            org.json.JSONArray files=new org.json.JSONArray();
            for(JSONObject e:written)files.put(e);
            JSONObject manifest=new JSONObject();
            try{
                manifest.put("schema","hierarchos-safetensors-export-v1").put("checkpoint",folder.getName())
                    .put("directory",dirName).put("files",files);
                if(portableHf){
                    manifest.put("portableModel",new JSONObject()
                        .put("format","safetensors").put("weights","model.safetensors")
                        .put("optimizerStateIncluded",false)
                        .put("nativeCheckpointArchive","hierarchos-checkpoint.zip"));
                }
            }catch(org.json.JSONException e){throw new IOException("Manifest encoding failed",e);}
            Path manifestStage=Files.createTempFile(app.getCacheDir().toPath(),".manifest-",".json");
            try{
                Files.write(manifestStage,manifest.toString(2).getBytes(java.nio.charset.StandardCharsets.UTF_8));
                JSONObject man=writeTreeFile(resolver,directory,"manifest.json",manifestStage,cancelled,progress);
                written.add(man);
            }finally{try{Files.deleteIfExists(manifestStage);}catch(IOException ignored){}}
            try{
                return new JSONObject().put("uri",directory.toString()).put("directory",dirName)
                    .put("files",written.size()).put("verified",true).put("atomic",atomic)
                    .put("persistedPermission",persisted).put("manifest",manifest);
            }catch(org.json.JSONException e){throw new IOException("Receipt encoding failed",e);}
        }catch(Exception failure){
            try{android.provider.DocumentsContract.deleteDocument(resolver,directory);}catch(Exception ignored){}
            if(failure instanceof IOException)throw (IOException)failure;
            throw new IOException("Export failed: "+failure.getMessage(),failure);
        }
    }

    private static void tagRole(JSONObject entry,String role) throws IOException {
        try{entry.put("role",role);}
        catch(org.json.JSONException e){throw new IOException("Manifest entry encoding failed",e);}
    }

    private static JSONObject writeTreeFile(android.content.ContentResolver resolver,Uri directory,
            String name,Path source,java.util.function.BooleanSupplier cancelled,
            java.util.function.Consumer<String> progress) throws IOException {
        long bytes=Files.size(source);
        progress.accept("Checking "+name+" · "+(bytes/MB)+" MiB");
        String digest=sha256(source);
        String tempName="."+name+".part-"+UUID.randomUUID().toString().substring(0,8);
        Uri temp=android.provider.DocumentsContract.createDocument(resolver,directory,"application/octet-stream",tempName);
        if(temp==null)throw new IOException("Provider refused to create "+name);
        copyTreeFile(resolver,temp,source,cancelled,name,progress);
        if(!digest.equals(treeDigest(resolver,temp)))throw new IOException(name+" failed read-back verification");
        Uri finalUri=null;
        try{finalUri=android.provider.DocumentsContract.renameDocument(resolver,temp,name);}catch(Exception ignored){}
        boolean staged=finalUri!=null && name.equals(treeDisplayName(resolver,finalUri));
        if(!staged){
            Uri toDelete=finalUri!=null?finalUri:temp;
            try{android.provider.DocumentsContract.deleteDocument(resolver,toDelete);}catch(Exception ignored){}
            finalUri=android.provider.DocumentsContract.createDocument(resolver,directory,"application/octet-stream",name);
            if(finalUri==null)throw new IOException("Provider refused to create "+name);
            copyTreeFile(resolver,finalUri,source,cancelled,name,progress);
            if(!digest.equals(treeDigest(resolver,finalUri)))throw new IOException(name+" failed read-back verification");
        }
        try{
            return new JSONObject().put("name",name).put("bytes",bytes).put("sha256",digest)
                .put("uri",finalUri.toString()).put("readBackVerified",true).put("atomic",staged);
        }catch(org.json.JSONException e){throw new IOException("Entry encoding failed",e);}
    }

    private static void copyTreeFile(android.content.ContentResolver resolver,Uri target,Path source,
            java.util.function.BooleanSupplier cancelled,String name,
            java.util.function.Consumer<String> progress) throws IOException {
        long total=Files.size(source), done=0, next=0;
        try(InputStream in=Files.newInputStream(source);
            OutputStream out=resolver.openOutputStream(target,"w")){
            if(out==null)throw new IOException("Provider refused to open output");
            byte[] buf=new byte[262144];
            for(int n;(n=in.read(buf))!=-1;){
                if(cancelled.getAsBoolean())throw Native.cancelled("Export cancelled");
                out.write(buf,0,n);
                done+=n;
                if(done>=next || done>=total){
                    progress.accept("Exporting "+name+" · "+(done/MB)+" / "+Math.max(1,total/MB)+" MiB");
                    next=done+4L*MB;
                }
            }
            out.flush();
        }
    }

    private static String treeDigest(android.content.ContentResolver resolver,Uri uri) throws IOException {
        java.security.MessageDigest digest;
        try{digest=java.security.MessageDigest.getInstance("SHA-256");}
        catch(java.security.NoSuchAlgorithmException e){throw new IOException("SHA-256 unavailable",e);}
        try(InputStream in=resolver.openInputStream(uri)){
            if(in==null)throw new IOException("Provider read-back unavailable; cannot verify the exported file");
            byte[] buf=new byte[262144];
            for(int n;(n=in.read(buf))!=-1;)digest.update(buf,0,n);
        }
        StringBuilder hex=new StringBuilder();
        for(byte b:digest.digest())hex.append(String.format(Locale.ROOT,"%02x",b));
        return hex.toString();
    }

    private static String treeDisplayName(android.content.ContentResolver resolver,Uri uri){
        try(Cursor c=resolver.query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
            if(c!=null && c.moveToFirst()){
                int i=c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if(i>=0)return c.getString(i);
            }
        }catch(Exception ignored){}
        return null;
    }

    private static Path stagePortableZip(Context app,File folder,List<String> names,
            java.util.function.Consumer<String> progress) throws IOException {
        Path root=folder.toPath();
        Path stage=Files.createTempFile(app.getCacheDir().toPath(),".export-",".zip");
        progress.accept("Packing portable checkpoint archive…");
        try{
            try(OutputStream out=Files.newOutputStream(stage);
                java.util.zip.ZipOutputStream zip=new java.util.zip.ZipOutputStream(out)){
                for(String name:names){
                    Path p=root.resolve(name);
                    if(!safeMemberName(name) || !Files.isRegularFile(p,LinkOption.NOFOLLOW_LINKS))
                        throw new IOException("Missing checkpoint member "+name);
                    progress.accept("Packing "+name);
                    zip.putNextEntry(new java.util.zip.ZipEntry(name));
                    Files.copy(p,zip);
                    zip.closeEntry();
                }
            }
            verifyStaged(stage,names);
            return stage;
        }catch(IOException|RuntimeException e){
            try{Files.deleteIfExists(stage);}catch(IOException ignored){}
            throw e;
        }
    }
}
