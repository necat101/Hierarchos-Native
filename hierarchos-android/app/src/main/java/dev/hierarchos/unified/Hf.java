package dev.hierarchos.unified;

import android.content.Context;
import java.io.*;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.*;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import org.json.*;

/**
 * Integrated Hugging Face model acquisition for Android Studio.
 *
 * Android owns only the platform-specific parts: bounded HTTPS transport with
 * Range resume, private storage, progress and cancellation. Every repository,
 * revision, inventory, compatibility, manifest and verification decision is
 * made by the shared Rust acquisition contract over JNI
 * ({@code hf_plan}, {@code hf_finalize}, {@code hf_verify}), the same
 * implementation Desktop Studio uses. A malformed or unsupported shared
 * response fails closed; there is no Java fallback that bypasses it.
 *
 * The license/identity manifest written by {@code hf_finalize} is
 * {@code hierarchos_hf_manifest.json} (format hierarchos-hf-acquisition-v1)
 * inside the private package folder. It is acquisition provenance only and
 * never enters checkpoint archive validation.
 */
final class Hf {
    static final String BASE = "https://huggingface.co";
    static final String MANIFEST = "hierarchos_hf_manifest.json";
    static final String MANIFEST_FORMAT = "hierarchos-hf-acquisition-v1";
    static final String PLAN_FORMAT = "hierarchos-hf-plan-v1";
    static final String RESOLVE_FORMAT = "hierarchos-hf-resolve-v1";
    static final long MB = 1024L * 1024;
    static final long RESERVE = 64 * MB;
    static final int MAX_RETRIES = 3;
    static final long MAX_METADATA = 8 * MB;
    static final long MAX_TREE = 64 * MB;
    static final long MAX_CONFIG = 2 * MB;
    static final long MAX_INDEX = 16 * MB;

    private Hf() {}

    // ---- transport helpers ----

    static String encodePath(String path) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < path.length(); i++) {
            char c = path.charAt(i);
            if (c == '/') out.append('/');
            else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
                    || c == '-' || c == '_' || c == '.' || c == '~') out.append(c);
            else {
                for (byte b : String.valueOf(c).getBytes(StandardCharsets.UTF_8))
                    out.append(String.format("%%%02X", b & 0xff));
            }
        }
        return out.toString();
    }

    static boolean retryable(int status) {
        return status == 408 || status == 429 || status >= 500;
    }

    static String statusError(int status, String target) {
        switch (status) {
            case 401:
            case 403:
                return "Hugging Face refused access to " + target + " (HTTP " + status
                    + "). The repository may be gated or private; Hierarchos Studio Android downloads public repositories only.";
            case 404:
                return "Hugging Face did not find " + target + " at the resolved commit (HTTP 404). Check the repository and revision.";
            case 429:
                return "Hugging Face rate-limited the request (HTTP 429). Try again later.";
            default:
                return "Hugging Face returned HTTP " + status + " for " + target + ".";
        }
    }

    private static HttpURLConnection open(String url, String range) throws IOException {
        String current = url;
        for (int redirect = 0; redirect <= 5; redirect++) {
            URL u = new URL(current);
            if (!"https".equals(u.getProtocol())) throw new IOException("Only HTTPS downloads are allowed.");
            HttpURLConnection c = (HttpURLConnection) u.openConnection();
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(30000);
            c.setReadTimeout(60000);
            c.setRequestProperty("User-Agent", "hierarchos-studio-android/0.1");
            c.setRequestProperty("Accept-Encoding", "identity");
            if (range != null) c.setRequestProperty("Range", range);
            int status = c.getResponseCode();
            if (status == 301 || status == 302 || status == 303 || status == 307 || status == 308) {
                String location = c.getHeaderField("Location");
                c.disconnect();
                if (location == null) throw new IOException("Hugging Face returned a redirect without a location.");
                URL next = new URL(u, location);
                if (!"https".equals(next.getProtocol()))
                    throw new IOException("Hugging Face redirected to a non-HTTPS location.");
                current = next.toString();
                continue;
            }
            return c;
        }
        throw new IOException("Too many redirects from Hugging Face.");
    }

    private static byte[] readSmall(String url, long limit, String what, BooleanSupplier cancelled) throws Exception {
        String last = "";
        for (int attempt = 1; attempt <= MAX_RETRIES; attempt++) {
            checkCancel(cancelled);
            HttpURLConnection c = null;
            try {
                c = open(url, null);
                int status = c.getResponseCode();
                if (status < 200 || status >= 300) {
                    String detail = statusError(status, what);
                    if (retryable(status)) { last = detail; sleep(500L * attempt, cancelled); continue; }
                    throw new IOException(detail);
                }
                try (InputStream in = c.getInputStream(); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
                    byte[] buf = new byte[65536];
                    long total = 0;
                    for (int n; (n = in.read(buf)) != -1; ) {
                        checkCancel(cancelled);
                        total += n;
                        if (total > limit) throw new IOException(what + " exceeds its size limit.");
                        out.write(buf, 0, n);
                    }
                    return out.toByteArray();
                }
            } catch (IOException e) {
                if (Native.isCancelled(e) || (e.getMessage() != null && (e.getMessage().contains("exceeds its size limit")
                        || e.getMessage().contains("refused access") || e.getMessage().contains("did not find")
                        || e.getMessage().contains("Only HTTPS") || e.getMessage().contains("redirect"))))
                    throw e;
                last = String.valueOf(e.getMessage());
                if (attempt < MAX_RETRIES) sleep(500L * attempt, cancelled);
            } finally {
                if (c != null) c.disconnect();
            }
        }
        throw new IOException(what + " could not be read from Hugging Face: " + last);
    }

    static void checkCancel(BooleanSupplier cancelled) throws IOException {
        if (cancelled.getAsBoolean()) throw Native.cancelled("Job stopped at a safe boundary");
    }

    static void sleep(long ms, BooleanSupplier cancelled) throws IOException {
        long end = System.currentTimeMillis() + ms;
        while (System.currentTimeMillis() < end) {
            checkCancel(cancelled);
            try { Thread.sleep(Math.min(50, Math.max(1, end - System.currentTimeMillis()))); }
            catch (InterruptedException e) { Thread.currentThread().interrupt(); throw Native.cancelled("Job stopped at a safe boundary"); }
        }
    }

    static String sha256(File file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(file)) {
            byte[] buf = new byte[65536];
            for (int n; (n = in.read(buf)) != -1; ) digest.update(buf, 0, n);
        }
        StringBuilder out = new StringBuilder();
        for (byte b : digest.digest()) out.append(String.format("%02x", b));
        return out.toString();
    }

    static File safeChild(File root, String rel) throws IOException {
        // Platform-boundary containment only: the repository path contract is
        // validated by the shared Rust plan. This guarantees that a downloaded
        // or verified relative path cannot escape its private directory.
        if (rel == null || rel.isEmpty() || rel.length() > 512 || rel.startsWith("/") || rel.endsWith("/")
                || rel.contains("\\") || rel.contains(":") || rel.indexOf('\0') >= 0)
            throw new IOException("Unsafe repository file path '" + rel + "'.");
        for (String part : rel.split("/", -1))
            if (part.isEmpty() || part.length() > 200 || part.equals(".") || part.equals(".."))
                throw new IOException("Unsafe repository file path '" + rel + "'.");
        File f = new File(root, rel.replace('/', File.separatorChar));
        String prefix = root.getCanonicalPath() + File.separator;
        if (!f.getCanonicalPath().startsWith(prefix))
            throw new IOException("Unsafe repository file path '" + rel + "'.");
        return f;
    }

    static boolean isHex(String value, int length) {
        if (value == null || value.length() != length) return false;
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
        }
        return true;
    }

    static void writeFile(File file, byte[] bytes) throws IOException {
        try (FileOutputStream out = new FileOutputStream(file)) {
            out.write(bytes);
            out.getFD().sync();
        }
    }

    // ---- shared contract calls ----

    static JSONObject sharedCall(String op, JSONObject request) throws Exception {
        JSONObject reply = Native.checked(new JSONObject().put("op", op).put("request", request));
        JSONObject contract = reply.optJSONObject("contract");
        if (contract == null)
            throw new IOException("Shared acquisition response for " + op + " is missing its contract object.");
        return contract;
    }

    static final class Plan {
        String repo, requested, resolved, modelType, weights;
        boolean sharded;
        long total = -1;
        List<JSONObject> files = new ArrayList<>();
        JSONObject compatibility;
        // Authentic repository tree listing exactly as fetched, kept for the
        // shared finalization contract (never reconstructed from the plan).
        String treeText;
    }

    static Plan plan(Context app, String repo, String revision, BooleanSupplier cancelled) throws Exception {
        String requestedRaw = revision == null ? "" : revision.trim();
        JSONObject resolveRequest = new JSONObject().put("repo", repo == null ? "" : repo);
        if (!requestedRaw.isEmpty()) resolveRequest.put("requested_revision", requestedRaw);
        JSONObject resolve = sharedCall("hf_plan", resolveRequest);
        if (!RESOLVE_FORMAT.equals(resolve.optString("format")))
            throw new IOException("Shared acquisition resolver returned an unsupported response.");
        String repository = resolve.getString("repository");
        String requested = resolve.getString("requested_revision");
        String revisionUrl = resolve.getString("revision_url");
        String repositoryUrl = resolve.getString("repository_url");
        if (!repositoryUrl.equals(BASE + "/" + repository))
            throw new IOException("Shared acquisition resolver returned an unexpected repository URL.");
        byte[] metadataBytes = readSmall(revisionUrl, MAX_METADATA, "repository description", cancelled);
        File metaDir = new File(app.getCacheDir(), "hf-meta-" + System.nanoTime());
        if (!metaDir.mkdirs()) throw new IOException("Could not create the acquisition metadata workspace.");
        try {
            File metadataFile = new File(metaDir, "metadata.json");
            writeFile(metadataFile, metadataBytes);
            // Metadata stage: the shared contract validates repository identity,
            // revision resolution and commit identity, then returns canonical URLs.
            JSONObject resolved = sharedCall("hf_plan", new JSONObject()
                .put("repo", repository)
                .put("requested_revision", requested)
                .put("metadataFile", metadataFile.getAbsolutePath()));
            if (!RESOLVE_FORMAT.equals(resolved.optString("format")))
                throw new IOException("Shared acquisition resolver returned an unsupported response.");
            String sha = resolved.getString("resolved_revision").toLowerCase(Locale.ROOT);
            if (!isHex(sha, 40))
                throw new IOException("Shared acquisition resolver did not return an immutable commit.");
            String treeUrl = resolved.getString("tree_url");
            repositoryUrl = resolved.getString("repository_url");
            if (!repositoryUrl.equals(BASE + "/" + resolved.getString("repository")))
                throw new IOException("Shared acquisition resolver returned an unexpected repository URL.");
            byte[] treeBytes = readSmall(treeUrl, MAX_TREE, "repository file listing", cancelled);
            String treeText = new String(treeBytes, StandardCharsets.UTF_8);
            // Transport hint only: whether the index file is fetched at all is
            // decided here, but the shared plan alone decides whether the index
            // is required, valid and which shards it references. A malformed
            // tree is passed through so the shared contract rejects it.
            boolean hasIndex = false;
            try {
                JSONArray treeArray = new JSONArray(treeText);
                for (int i = 0; i < treeArray.length(); i++) {
                    JSONObject item = treeArray.optJSONObject(i);
                    if (item != null && "file".equals(item.optString("type"))
                            && "model.safetensors.index.json".equals(item.optString("path")))
                        hasIndex = true;
                }
            } catch (JSONException ignored) {}
            String fileBase = repositoryUrl + "/resolve/" + sha + "/";
            byte[] configBytes = readSmall(fileBase + "config.json", MAX_CONFIG, "config.json", cancelled);
            File treeFile = new File(metaDir, "tree.json");
            File configFile = new File(metaDir, "config.json");
            writeFile(treeFile, treeBytes);
            writeFile(configFile, configBytes);
            JSONObject planRequest = new JSONObject()
                .put("repo", repository)
                .put("requested_revision", requested)
                .put("metadataFile", metadataFile.getAbsolutePath())
                .put("treeFile", treeFile.getAbsolutePath())
                .put("configFile", configFile.getAbsolutePath());
            if (hasIndex) {
                byte[] indexBytes = readSmall(fileBase + "model.safetensors.index.json", MAX_INDEX,
                    "model.safetensors.index.json", cancelled);
                File indexFile = new File(metaDir, "index.json");
                writeFile(indexFile, indexBytes);
                planRequest.put("indexFile", indexFile.getAbsolutePath());
            }
            JSONObject contract = sharedCall("hf_plan", planRequest);
            if (!PLAN_FORMAT.equals(contract.optString("format")))
                throw new IOException("Shared acquisition plan returned an unsupported format.");
            Plan plan = new Plan();
            plan.repo = contract.getString("repository");
            if (!plan.repo.equals(repository))
                throw new IOException("Shared acquisition plan returned a different repository.");
            plan.requested = contract.getString("requested_revision");
            plan.resolved = contract.getString("resolved_revision").toLowerCase(Locale.ROOT);
            if (!isHex(plan.resolved, 40) || !plan.resolved.equals(sha))
                throw new IOException("Shared acquisition plan resolved to an unexpected commit.");
            JSONObject compatibility = contract.optJSONObject("compatibility");
            JSONArray files = contract.optJSONArray("files");
            if (compatibility == null || files == null || files.length() == 0)
                throw new IOException("Shared acquisition plan is incomplete.");
            plan.compatibility = compatibility;
            plan.modelType = compatibility.optString("architecture",
                compatibility.optString("model_type", "<unspecified>"));
            plan.weights = contract.getString("weights");
            plan.sharded = contract.getBoolean("sharded");
            plan.treeText = treeText;
            plan.total = contract.isNull("total_bytes") ? -1 : contract.getLong("total_bytes");
            for (int i = 0; i < files.length(); i++) {
                JSONObject f = files.optJSONObject(i);
                if (f == null || f.optString("path", "").isEmpty())
                    throw new IOException("Shared acquisition plan has a malformed file entry.");
                String member = f.optString("path");
                // Android's native shard admission stores shards directly in
                // the package folder. Reject nested shard paths from the
                // shared plan before any weight is downloaded rather than
                // downloading a package that import would refuse.
                if (plan.sharded && member.endsWith(".safetensors") && member.contains("/"))
                    throw new IOException("Sharded repository uses shard subfolders, which this Android build does not support: " + member);
                plan.files.add(f);
            }
            return plan;
        } finally {
            deleteTree(metaDir);
        }
    }

    // ---- download and finalization ----

    static String parseContentRange(String header) throws IOException {
        if (header == null) throw new IOException("Resumed download response has no Content-Range.");
        String value = header.trim();
        if (!value.startsWith("bytes ")) throw new IOException("Invalid Content-Range header.");
        String rest = value.substring(6);
        int slash = rest.indexOf('/');
        int dash = rest.indexOf('-');
        if (slash < 0 || dash < 0 || dash > slash) throw new IOException("Invalid Content-Range header.");
        return rest.substring(0, dash).trim() + ":" + rest.substring(dash + 1, slash).trim() + ":" + rest.substring(slash + 1).trim();
    }

    static void deleteTree(File file) {
        File[] children = file.listFiles();
        if (children != null) for (File c : children) deleteTree(c);
        file.delete();
    }

    static void atomicWrite(File target, byte[] bytes) throws IOException {
        File stage = new File(target.getParentFile(), "." + target.getName() + ".writing-" + System.nanoTime());
        try (FileOutputStream out = new FileOutputStream(stage)) {
            out.write(bytes);
            out.getFD().sync();
        }
        try {
            Files.move(stage.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException e) {
            Files.move(stage.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
        } finally {
            stage.delete();
        }
    }

    static JSONObject acquire(Context app, String repo, String revision, Consumer<JSONObject> progress,
                              BooleanSupplier cancelled) throws Exception {
        long started = android.os.SystemClock.elapsedRealtime();
        progress.accept(new JSONObject().put("phase", "hf_download").put("stage", "checking").put("file", "Resolving repository"));
        Plan plan = plan(app, repo, revision, cancelled);
        String resolved = plan.resolved;
        File filesDir = app.getFilesDir();
        File modelsDir = new File(filesDir, "models");
        File indexDir = new File(filesDir, "hf-index");
        File stagingBase = new File(filesDir, "hf-staging");
        Files.createDirectories(modelsDir.toPath());
        Files.createDirectories(indexDir.toPath());
        String slug = plan.repo.replace('/', '~');

        // Completed cache: the acquisition index maps this immutable commit
        // to an already validated private model package. The shared verifier
        // re-hashes the package and its provenance manifest before reuse;
        // the index alone is never trusted.
        File indexFile = new File(indexDir, slug + ".json");
        File manifestStore = new File(indexDir, slug + ".manifest.json");
        if (indexFile.isFile()) {
            try {
                JSONObject idx = new JSONObject(new String(Files.readAllBytes(indexFile.toPath()), StandardCharsets.UTF_8));
                if (resolved.equals(idx.optString("resolved_revision")) && plan.repo.equals(idx.optString("repository"))) {
                    File target = new File(modelsDir, idx.getString("id"));
                    if (target.isDirectory()) {
                        progress.accept(new JSONObject().put("phase", "hf_download").put("stage", "checking cache").put("file", "Verifying cached copy"));
                        JSONObject verified = sharedCall("hf_verify", new JSONObject().put("dir", target.getAbsolutePath()));
                        JSONObject manifest = verified.optJSONObject("manifest");
                        if (manifest == null || !MANIFEST_FORMAT.equals(manifest.optString("format"))
                                || !plan.repo.equals(manifest.optString("repository"))
                                || !resolved.equals(manifest.optString("resolved_revision")))
                            throw new IOException("Cached acquisition manifest failed shared verification.");
                        JSONObject meta = Native.checked(new JSONObject().put("op", "validate").put("model", target.getAbsolutePath()));
                        if (meta.getString("weights").equals(idx.getString("weights"))
                                && meta.getString("config").equals(idx.getString("config"))
                                && meta.getString("tokenizer").equals(idx.getString("tokenizer"))) {
                            meta.put("id", idx.getString("id"));
                            if (!meta.has("displayName")) meta.put("displayName", plan.repo);
                            JSONObject out = new JSONObject();
                            out.put("repository", plan.repo).put("requested_revision", plan.requested).put("resolved_revision", resolved)
                                .put("cached", true).put("directory", target.getAbsolutePath()).put("meta", meta)
                                .put("manifest", manifest).put("architecture", plan.modelType)
                                .put("files", manifest.getJSONArray("files").length())
                                .put("total_bytes", manifest.getLong("total_bytes"))
                                .put("sharded", manifest.optBoolean("sharded", plan.sharded))
                                .put("elapsed_ms", android.os.SystemClock.elapsedRealtime() - started);
                            return out;
                        }
                    }
                }
            } catch (Exception stale) {
                // Stale or damaged cache index: fall through and acquire again.
            }
        }

        File staging = new File(new File(stagingBase, slug), resolved);
        try {
        File staleLegacy = new File(staging, MANIFEST);
        if (staleLegacy.exists()) staleLegacy.delete(); // incomplete previous attempt
        Files.createDirectories(staging.toPath());
        long usable = staging.getUsableSpace();
        if (plan.total >= 0 && usable < plan.total + RESERVE)
            throw new IOException("Insufficient storage: downloading " + plan.repo + " needs about "
                + ((plan.total + RESERVE) / MB) + " MiB including a 64 MiB reserve, but only " + (usable / MB) + " MiB is free. Free space or choose a smaller model.");

        long done = 0;
        long lastProgress = 0;
        int filesDone = 0;
        for (int fi = 0; fi < plan.files.size(); fi++) {
            checkCancel(cancelled);
            JSONObject f = plan.files.get(fi);
            String path = f.getString("path");
            long size = f.isNull("bytes") ? -1 : f.getLong("bytes");
            String sha = f.isNull("sha256") ? "" : f.getString("sha256").toLowerCase(Locale.ROOT);
            File dest = safeChild(staging, path);
            if (dest.getParentFile() != null) Files.createDirectories(dest.getParentFile().toPath());
            File part = new File(dest.getParentFile(), "." + dest.getName() + ".part");
            if (size >= 0 && staging.getUsableSpace() < size + RESERVE)
                throw new IOException("Insufficient storage: '" + path + "' needs " + ((size + RESERVE) / MB) + " MiB including reserve; only " + (staging.getUsableSpace() / MB) + " MiB is free.");
            // Reuse an already complete file only when its integrity is verifiable.
            if (dest.isFile()) {
                if (!sha.isEmpty() && (size < 0 || dest.length() == size) && sha256(dest).equals(sha)) {
                    done += dest.length();
                    filesDone++;
                    progress.accept(new JSONObject().put("phase", "hf_download").put("stage", "download")
                        .put("file", path).put("bytes", dest.length()).put("totalBytes", plan.total)
                        .put("done", done).put("total", plan.total).put("filesDone", filesDone).put("filesTotal", plan.files.size()).put("reused", true));
                    continue;
                }
                if (dest.isDirectory()) throw new IOException("Download folder has a directory where '" + path + "' belongs.");
                dest.delete();
            }
            boolean resumable = !sha.isEmpty();
            if (!resumable) part.delete();
            if (resumable && part.isFile()) {
                if (size >= 0 && part.length() == size) {
                    if (sha256(part).equals(sha)) {
                        publish(part, dest);
                        done += part.length();
                        filesDone++;
                        progress.accept(new JSONObject().put("phase", "hf_download").put("stage", "download")
                            .put("file", path).put("bytes", size).put("totalBytes", plan.total)
                            .put("done", done).put("total", plan.total).put("filesDone", filesDone).put("filesTotal", plan.files.size()).put("reused", false).put("resumed", true));
                        continue;
                    }
                    part.delete();
                } else if (size >= 0 && part.length() > size) {
                    part.delete();
                }
            }
            String url = BASE + "/" + plan.repo + "/resolve/" + resolved + "/" + encodePath(path);
            int attempt = 0;
            while (true) {
                checkCancel(cancelled);
                attempt++;
                if (attempt > 1) sleep(500L * (attempt - 1), cancelled);
                long offset = resumable && part.isFile() ? part.length() : 0;
                if (!resumable) part.delete();
                HttpURLConnection c = null;
                boolean limitError = false;
                try {
                    c = open(url, offset > 0 ? "bytes=" + offset + "-" : null);
                    int status = c.getResponseCode();
                    if (status == 416 && offset > 0) {
                        part.delete();
                        if (attempt >= MAX_RETRIES)
                            throw new IOException("Hugging Face could not resume '" + path + "'.");
                        continue;
                    }
                    if (status == 401 || status == 403 || status == 404)
                        throw new IOException(statusError(status, "'" + path + "'"));
                    if (status != 200 && status != 206) {
                        String msg = statusError(status, "'" + path + "'");
                        if (retryable(status)) {
                            if (attempt >= MAX_RETRIES)
                                throw new IOException("Download of '" + path + "' failed after " + attempt + " attempts: " + msg);
                            continue;
                        }
                        throw new IOException(msg);
                    }
                    long start;
                    long fileTotal;
                    if (status == 206) {
                        String[] cr = parseContentRange(c.getHeaderField("Content-Range")).split(":");
                        long rangeStart = Long.parseLong(cr[0]);
                        long rangeTotal = "*".equals(cr[2]) ? -1 : Long.parseLong(cr[2]);
                        if (rangeStart != offset || (size >= 0 && rangeTotal >= 0 && rangeTotal != size)) {
                            part.delete();
                            if (attempt >= MAX_RETRIES)
                                throw new IOException("Hugging Face could not resume '" + path + "' consistently.");
                            continue;
                        }
                        start = offset;
                        fileTotal = size >= 0 ? size : rangeTotal;
                    } else {
                        long length = c.getContentLengthLong();
                        if (size >= 0 && length >= 0 && length != size)
                            throw new IOException("Hugging Face reported " + length + " bytes but the resolved revision lists " + size + " bytes.");
                        start = 0;
                        fileTotal = size >= 0 ? size : length;
                    }
                    long written = start;
                    try (FileOutputStream out = new FileOutputStream(part, start > 0)) {
                        try (InputStream in = c.getInputStream()) {
                            byte[] buf = new byte[65536];
                            for (int n; (n = in.read(buf)) != -1; ) {
                                checkCancel(cancelled);
                                if (fileTotal >= 0 && written + n > fileTotal) {
                                    limitError = true;
                                    throw new IOException("Hugging Face sent more bytes than the resolved revision declares for '" + path + "'.");
                                }
                                out.write(buf, 0, n);
                                written += n;
                                long now = android.os.SystemClock.elapsedRealtime();
                                if (now - lastProgress >= 100 || (fileTotal >= 0 && written == fileTotal)) {
                                    lastProgress = now;
                                    progress.accept(new JSONObject().put("phase", "hf_download").put("stage", "download")
                                        .put("file", path).put("bytes", written).put("fileTotal", fileTotal)
                                        .put("done", done + written).put("total", plan.total)
                                        .put("filesDone", filesDone).put("filesTotal", plan.files.size())
                                        .put("resumed", start > 0));
                                }
                            }
                        }
                        out.getFD().sync();
                    } catch (IOException io) {
                        String m = String.valueOf(io.getMessage());
                        if (Native.isCancelled(io)) throw io;
                        if (limitError) throw io;
                        if (m.contains("No space") || m.contains("ENOSPC"))
                            throw new IOException("Insufficient storage while writing '" + path + "': " + m);
                        if (attempt >= MAX_RETRIES)
                            throw new IOException("Download of '" + path + "' failed after " + attempt + " attempts: " + m);
                        continue;
                    }
                    if (fileTotal >= 0 && written != fileTotal) {
                        part.delete();
                        if (attempt >= MAX_RETRIES)
                            throw new IOException("Downloaded '" + path + "' has " + written + " bytes; the resolved revision lists " + fileTotal + " bytes.");
                        continue;
                    }
                    if (!sha.isEmpty() && !sha256(part).equals(sha)) {
                        part.delete();
                        if (attempt >= MAX_RETRIES)
                            throw new IOException("Downloaded '" + path + "' failed SHA-256 verification against the resolved revision; the partial file was discarded.");
                        continue;
                    }
                    publish(part, dest);
                    long bytes = dest.length();
                    done += bytes;
                    filesDone++;
                    progress.accept(new JSONObject().put("phase", "hf_download").put("stage", "download")
                        .put("file", path).put("bytes", bytes).put("fileTotal", bytes)
                        .put("done", done).put("total", plan.total)
                        .put("filesDone", filesDone).put("filesTotal", plan.files.size()).put("resumed", start > 0));
                    break;
                } catch (IOException e) {
                    String m = String.valueOf(e.getMessage());
                    if (Native.isCancelled(e) || m.contains("refused access")
                            || m.contains("did not find") || m.contains("Insufficient storage")
                            || m.contains("Only HTTPS") || m.contains("redirect")
                            || m.contains("more bytes than") || m.contains("reported ")
                            || m.contains("failed SHA-256") || m.contains("could not resume")
                            || m.contains("bytes; the resolved revision lists"))
                        throw e;
                    if (attempt >= MAX_RETRIES)
                        throw new IOException("Download of '" + path + "' failed after " + attempt + " attempts: " + m);
                    // Partial file stays for Range resume on the next attempt.
                } finally {
                    if (c != null) c.disconnect();
                }
            }
        }
        checkCancel(cancelled);
        progress.accept(new JSONObject().put("phase", "hf_download").put("stage", "verifying").put("file", "Verifying files and writing manifest"));

        // Shared finalization: every planned file is verified against the
        // resolved repository tree, unexpected or partial content is rejected,
        // and the acquisition manifest is written atomically into the package.
        JSONObject finalized;
        {
            File treeFile = new File(staging.getParentFile(), "." + resolved + ".tree-" + System.nanoTime() + ".json");
            try {
                writeFile(treeFile, plan.treeText.getBytes(StandardCharsets.UTF_8));
                finalized = sharedCall("hf_finalize", new JSONObject()
                    .put("dir", staging.getAbsolutePath())
                    .put("repo", plan.repo)
                    .put("requested_revision", plan.requested)
                    .put("resolved_revision", resolved)
                    .put("treeFile", treeFile.getAbsolutePath())
                    .put("now_unix", System.currentTimeMillis() / 1000));
            } finally {
                treeFile.delete();
            }
        }
        JSONObject manifest = finalized.optJSONObject("manifest");
        if (manifest == null || !MANIFEST_FORMAT.equals(manifest.optString("format"))
                || !plan.repo.equals(manifest.optString("repository"))
                || !resolved.equals(manifest.optString("resolved_revision"))
                || !plan.weights.equals(manifest.optString("weights"))
                || manifest.optBoolean("sharded") != plan.sharded)
            throw new IOException("Shared acquisition finalization returned an inconsistent manifest.");
        long totalBytes = manifest.getLong("total_bytes");

        // Native validation: package identity, tokenizer and backend
        // compatibility come from the shared backend.
        JSONObject meta = Native.checked(new JSONObject().put("op", "validate").put("model", staging.getAbsolutePath()));
        String id = meta.getString("weights") + "-" + meta.getString("config") + "-" + meta.getString("tokenizer");
        if (meta.has("tokenizerConfig"))
            id += "-" + meta.getString("tokenizerConfig").substring(0, 32);
        meta.put("id", id);
        if (!meta.has("displayName")) meta.put("displayName", plan.repo);
        File target = new File(modelsDir, id);
        if (target.isDirectory()) {
            JSONObject prior = Native.checked(new JSONObject().put("op", "validate").put("model", target.getAbsolutePath()));
            for (String key : new String[]{"weights", "config", "tokenizer"})
                if (!prior.getString(key).equals(meta.getString(key)))
                    throw new IOException("Stored package integrity failure.");
            if (prior.has("tokenizerConfig") != meta.has("tokenizerConfig")
                    || (meta.has("tokenizerConfig") && !prior.getString("tokenizerConfig").equals(meta.getString("tokenizerConfig"))))
                throw new IOException("Stored package chat metadata mismatch.");
            // The stored package has the same model identity. The shared
            // finalizer's manifest is authoritative for the full file set
            // (optional tokenizer assets can grow between app versions), so
            // every listed file must exist in the stored package with the
            // exact recorded bytes. Missing or stale optional files are
            // restored from the fully verified staging copy; a model file
            // mismatch is an integrity failure.
            JSONArray listed = manifest.getJSONArray("files");
            for (int i = 0; i < listed.length(); i++) {
                JSONObject f = listed.getJSONObject(i);
                String path = f.getString("path");
                long bytes = f.getLong("bytes");
                String sha = f.getString("sha256");
                File stored = safeChild(target, path);
                if (stored.isFile() && stored.length() == bytes && sha256(stored).equalsIgnoreCase(sha))
                    continue;
                if (stored.exists() && !stored.isFile())
                    throw new IOException("Stored package integrity failure.");
                File staged = safeChild(staging, path);
                if (!staged.isFile() || staged.length() != bytes || !sha256(staged).equalsIgnoreCase(sha))
                    throw new IOException("Stored package integrity failure.");
                if (stored.getParentFile() != null) Files.createDirectories(stored.getParentFile().toPath());
                File temp = new File(stored.getParentFile(), "." + stored.getName() + ".sync-" + System.nanoTime());
                Files.copy(staged.toPath(), temp.toPath(), StandardCopyOption.REPLACE_EXISTING);
                try {
                    Files.move(temp.toPath(), stored.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                    Files.move(temp.toPath(), stored.toPath(), StandardCopyOption.REPLACE_EXISTING);
                } finally {
                    temp.delete();
                }
            }
            // The finalized manifest is authoritative for the stored package.
            // Replace any older or missing copy so the shared verifier checks
            // the full current inventory and the package and index manifests
            // stay identical after a schema/discovery migration.
            File storedManifest = new File(target, MANIFEST);
            byte[] authoritativeManifest = Files.readAllBytes(new File(staging, MANIFEST).toPath());
            if (!storedManifest.isFile()
                    || !java.util.Arrays.equals(Files.readAllBytes(storedManifest.toPath()), authoritativeManifest))
                atomicWrite(storedManifest, authoritativeManifest);
            deleteTree(staging);
        } else {
            Files.write(new File(staging, "package.json").toPath(), meta.toString().getBytes(StandardCharsets.UTF_8));
            Files.createDirectories(target.getParentFile().toPath());
            try {
                Files.move(staging.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE);
            } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                Files.move(staging.toPath(), target.toPath());
            }
        }
        atomicWrite(manifestStore, manifest.toString(2).getBytes(StandardCharsets.UTF_8));
        JSONObject index = new JSONObject();
        index.put("repository", plan.repo);
        index.put("requested_revision", plan.requested);
        index.put("resolved_revision", resolved);
        index.put("id", id);
        index.put("weights", meta.getString("weights"));
        index.put("config", meta.getString("config"));
        index.put("tokenizer", meta.getString("tokenizer"));
        index.put("architecture", plan.modelType);
        index.put("sharded", plan.sharded);
        index.put("total_bytes", totalBytes);
        index.put("file_count", manifest.getJSONArray("files").length());
        index.put("acquired_at_unix", manifest.optLong("acquired_at_unix", 0));
        try {
            atomicWrite(indexFile, index.toString(2).getBytes(StandardCharsets.UTF_8));
        } catch (IOException ignored) {
            // Acquisition and import succeeded; the index only accelerates reuse.
        }
        JSONObject out = new JSONObject();
        out.put("repository", plan.repo).put("requested_revision", plan.requested).put("resolved_revision", resolved)
            .put("cached", false).put("directory", target.getAbsolutePath()).put("meta", meta)
            .put("manifest", manifest).put("architecture", plan.modelType)
            .put("files", manifest.getJSONArray("files").length()).put("total_bytes", totalBytes)
            .put("sharded", plan.sharded)
            .put("elapsed_ms", android.os.SystemClock.elapsedRealtime() - started);
        return out;
        } finally {
            // Cancellation or a terminal failure never leaves incomplete staged
            // bytes behind. Inside one acquisition the retry loop still keeps
            // its partial file for Range resume; the directory is removed only
            // when the acquisition itself exits unsuccessfully.
            if (staging.exists()) deleteTree(staging);
            File stagingParent = staging.getParentFile();
            if (stagingParent != null && stagingParent.isDirectory()) {
                String[] remaining = stagingParent.list();
                if (remaining != null && remaining.length == 0) stagingParent.delete();
            }
        }
    }

    static void publish(File part, File dest) throws IOException {
        if (dest.exists() && !dest.delete()) throw new IOException("Could not replace '" + dest.getName() + "'.");
        try {
            Files.move(part.toPath(), dest.toPath(), StandardCopyOption.ATOMIC_MOVE);
        } catch (java.nio.file.AtomicMoveNotSupportedException e) {
            Files.move(part.toPath(), dest.toPath(), StandardCopyOption.REPLACE_EXISTING);
        }
    }
}
