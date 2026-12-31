package dev.hierarchos.unified;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.nio.file.attribute.BasicFileAttributes;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.zip.*;
import org.json.*;

/**
 * Focused workspace backup and restore for signing migration.
 *
 * The archive contains a versioned manifest (relative paths, per-file sizes
 * and SHA-256), a sanitized preferences document, and the files under the
 * workspace roots (models, datasets, checkpoints, hf-index). Transient
 * caches, staging downloads, job state, credentials and SAF folder grants
 * are never included. Restore validates the entire archive into private
 * staging before activation and requires an empty file workspace so
 * existing data is never silently overwritten.
 */
final class WorkspaceBackup {
    static final String SCHEMA="hierarchos-workspace-backup-v1";
    static final String PREFS_FORMAT="hierarchos-workspace-prefs-v1";
    static final String MANIFEST_NAME="manifest.json";
    static final String PREFS_NAME="workspace.json";
    static final String FILES_PREFIX="files/";
    static final String PORTABLE_PREFIX="@FILES@";
    static final String[] ROOTS={"models","datasets","checkpoints","hf-index"};
    static final long MAX_MANIFEST_BYTES=32L*1024*1024;
    static final long MAX_PREFS_BYTES=8L*1024*1024;
    static final int MAX_ENTRIES=100000;
    static final long MAX_TOTAL_BYTES=1L<<40; // 1 TiB safety bound; free-space check is stricter
    static final long RESERVE_BYTES=64L*1024*1024;
    static final long ZIP_TIME=315532800000L; // 1980-01-01, portable ZIP epoch
    static final String[] LIMITATIONS={
        "Cache directories, partial Hugging Face downloads and transient job state are not included.",
        "Credentials and authentication tokens are never included.",
        "Output-folder SAF permissions are not transferable; choose the folder again after restore.",
        "The app signing key is not part of the backup; the owner signs the distribution APK separately.",
        "When base models are excluded, they must be re-imported or downloaded before using them."
    };
    private static final String[] DISALLOWED_KEYS={"running","pausedTraining"};
    private static final String[] SENSITIVE_KEY_PARTS={
        "token","secret","password","passwd","credential","apikey","api_key",
        "private_key","privatekey","authorization","bearer","cookie","license"
    };

    private WorkspaceBackup(){}

    static final class CancelledException extends IOException {
        CancelledException(String message){super(message);}
    }

    private static final class EntryInfo {
        final String path; // archive path: files/<root>/<relative>
        final Path file;
        long bytes;
        String sha256;
        EntryInfo(String path,Path file){this.path=path;this.file=file;}
    }

    private static final class ArchiveEntry {
        final String path;
        final long bytes;
        final String sha256;
        ArchiveEntry(String path,long bytes,String sha256){this.path=path;this.bytes=bytes;this.sha256=sha256;}
    }

    static final class RestorePlan {
        final Path root;
        final Path stage;
        final LinkedHashMap<String,Object> preferences;
        final int entryCount;
        final long totalBytes;
        final long excludedModels;
        final boolean includesModels;
        final JSONObject manifest;
        int state; // 0=staged, 1=activated, 2=discarded/rolled back, 3=completed
        RestorePlan(Path root,Path stage,LinkedHashMap<String,Object> preferences,int entryCount,
                long totalBytes,long excludedModels,boolean includesModels,JSONObject manifest){
            this.root=root;this.stage=stage;this.preferences=preferences;this.entryCount=entryCount;
            this.totalBytes=totalBytes;this.excludedModels=excludedModels;this.includesModels=includesModels;
            this.manifest=manifest;
        }
        Map<String,Object> preferences(){return Collections.unmodifiableMap(preferences);}
        int entryCount(){return entryCount;}
        long totalBytes(){return totalBytes;}
        long excludedModels(){return excludedModels;}
        boolean includesModels(){return includesModels;}
    }

    // ---- backup ----

    static JSONObject backup(File filesDir,Map<String,?> preferences,boolean includeModels,
            OutputStream destination,BooleanSupplier cancelled,Consumer<String> progress,String appVersion)
            throws IOException {
        if(destination==null)throw new IOException("No backup destination was provided.");
        Path root=filesDir.toPath().toAbsolutePath().normalize();
        if(!Files.isDirectory(root))throw new IOException("App storage is unavailable.");
        String sourcePath=root.toString();
        JSONObject prefsDoc=encodePreferences(preferences,sourcePath);
        byte[] prefsBytes=prefsDoc.toString().getBytes(StandardCharsets.UTF_8);
        if(prefsBytes.length>MAX_PREFS_BYTES)throw new IOException("Workspace preferences are too large to back up.");

        ArrayList<EntryInfo> entries=new ArrayList<>();
        JSONArray excludedModels=new JSONArray();
        for(String name:ROOTS){
            Path dir=root.resolve(name);
            if(!Files.exists(dir,LinkOption.NOFOLLOW_LINKS))continue;
            if(Files.isSymbolicLink(dir)||!Files.isDirectory(dir,LinkOption.NOFOLLOW_LINKS))
                throw new IOException("Unsupported workspace root: "+name);
            if("models".equals(name)&&!includeModels){
                describeExcludedModels(root,dir,excludedModels,cancelled);
                continue;
            }
            collectFiles(root,dir,entries,cancelled);
        }
        entries.sort(Comparator.comparing(e->e.path));
        if(entries.size()>MAX_ENTRIES)throw new IOException("Workspace has too many files to back up safely.");

        long total=prefsBytes.length;
        for(int i=0;i<entries.size();i++){
            checkCancel(cancelled);
            EntryInfo e=entries.get(i);
            e.bytes=Files.size(e.file);
            e.sha256=sha256File(e.file,cancelled);
            total=safeAdd(total,e.bytes);
            report(progress,"Backing up workspace · verifying "+(i+1)+"/"+entries.size()+" files");
        }
        JSONObject manifest=new JSONObject();
        try{
            manifest.put("schema",SCHEMA)
                .put("created_epoch_ms",System.currentTimeMillis())
                .put("app_version",appVersion==null?"":appVersion)
                .put("platform","android")
                .put("includes_models",includeModels)
                .put("preferences",new JSONObject().put("path",PREFS_NAME)
                    .put("bytes",prefsBytes.length).put("sha256",sha256Bytes(prefsBytes)))
                .put("total_bytes",total);
            JSONArray list=new JSONArray();
            for(EntryInfo e:entries)
                list.put(new JSONObject().put("path",e.path).put("bytes",e.bytes).put("sha256",e.sha256));
            manifest.put("entries",list);
            manifest.put("excluded",new JSONObject().put("models",excludedModels));
            JSONArray limitations=new JSONArray();
            for(String s:LIMITATIONS)limitations.put(s);
            manifest.put("limitations",limitations);
        }catch(JSONException e){
            throw new IOException("Backup manifest could not be encoded.",e);
        }
        byte[] manifestBytes=manifest.toString().getBytes(StandardCharsets.UTF_8);
        if(manifestBytes.length>MAX_MANIFEST_BYTES)throw new IOException("Workspace backup manifest is too large.");
        writeArchive(destination,manifestBytes,prefsBytes,entries,cancelled,progress);
        return manifest;
    }

    private static void describeExcludedModels(Path root,Path modelsDir,JSONArray out,BooleanSupplier cancelled)
            throws IOException {
        ArrayList<Path> children=new ArrayList<>();
        try(DirectoryStream<Path> stream=Files.newDirectoryStream(modelsDir)){
            for(Path p:stream)children.add(p);
        }
        children.sort(Comparator.comparing(p->p.getFileName().toString()));
        for(Path child:children){
            checkCancel(cancelled);
            final long[] counts={0,0};
            if(Files.isSymbolicLink(child))throw new IOException("Symbolic links are not supported in workspace backup.");
            if(Files.isDirectory(child,LinkOption.NOFOLLOW_LINKS)){
                Files.walkFileTree(child,new SimpleFileVisitor<Path>(){
                    @Override public FileVisitResult preVisitDirectory(Path dir,BasicFileAttributes attrs)throws IOException{
                        checkCancel(cancelled);
                        if(Files.isSymbolicLink(dir))throw new IOException("Symbolic links are not supported in workspace backup.");
                        return FileVisitResult.CONTINUE;
                    }
                    @Override public FileVisitResult visitFile(Path file,BasicFileAttributes attrs)throws IOException{
                        checkCancel(cancelled);
                        if(Files.isSymbolicLink(file)||!attrs.isRegularFile())
                            throw new IOException("Unsupported workspace entry in excluded models.");
                        counts[0]++;counts[1]+=attrs.size();
                        return FileVisitResult.CONTINUE;
                    }
                });
            }else if(Files.isRegularFile(child,LinkOption.NOFOLLOW_LINKS)){
                counts[0]=1;counts[1]=Files.size(child);
            }else throw new IOException("Unsupported workspace entry in excluded models.");
            try{
                out.put(new JSONObject().put("id",child.getFileName().toString())
                    .put("files",counts[0]).put("bytes",counts[1]));
            }catch(JSONException e){throw new IOException("Excluded model inventory could not be encoded.",e);}
        }
    }

    private static void collectFiles(Path filesRoot,Path start,ArrayList<EntryInfo> entries,BooleanSupplier cancelled)
            throws IOException {
        Files.walkFileTree(start,new SimpleFileVisitor<Path>(){
            @Override public FileVisitResult preVisitDirectory(Path dir,BasicFileAttributes attrs)throws IOException{
                checkCancel(cancelled);
                if(Files.isSymbolicLink(dir))throw new IOException("Symbolic links are not supported in workspace backup.");
                return FileVisitResult.CONTINUE;
            }
            @Override public FileVisitResult visitFile(Path file,BasicFileAttributes attrs)throws IOException{
                checkCancel(cancelled);
                if(Files.isSymbolicLink(file)||!attrs.isRegularFile())
                    throw new IOException("Unsupported workspace entry: "+filesRoot.relativize(file));
                String rel=filesRoot.relativize(file).toString().replace(File.separatorChar,'/');
                String archivePath=FILES_PREFIX+rel;
                if(!safeArchivePath(archivePath,true))
                    throw new IOException("Workspace file name cannot be backed up safely: "+rel);
                entries.add(new EntryInfo(archivePath,file));
                if(entries.size()>MAX_ENTRIES)throw new IOException("Workspace has too many files to back up safely.");
                return FileVisitResult.CONTINUE;
            }
            @Override public FileVisitResult visitFileFailed(Path file,IOException exc)throws IOException{throw exc;}
        });
    }

    private static void writeArchive(OutputStream destination,byte[] manifestBytes,byte[] prefsBytes,
            List<EntryInfo> entries,BooleanSupplier cancelled,Consumer<String> progress)throws IOException {
        ZipOutputStream zip=new ZipOutputStream(new BufferedOutputStream(destination,65536));
        try{
            writeZipBytes(zip,MANIFEST_NAME,manifestBytes);
            checkCancel(cancelled);
            writeZipBytes(zip,PREFS_NAME,prefsBytes);
            byte[] buffer=new byte[65536];
            for(int i=0;i<entries.size();i++){
                checkCancel(cancelled);
                EntryInfo e=entries.get(i);
                ZipEntry ze=new ZipEntry(e.path);
                ze.setTime(ZIP_TIME);
                zip.putNextEntry(ze);
                MessageDigest digest=digest();
                long written=0;
                try(InputStream in=Files.newInputStream(e.file,LinkOption.NOFOLLOW_LINKS)){
                    int n;
                    while((n=in.read(buffer))!=-1){
                        checkCancel(cancelled);
                        written+=n;
                        if(written>e.bytes)throw new IOException("File changed while backing up: "+e.path);
                        digest.update(buffer,0,n);
                        zip.write(buffer,0,n);
                    }
                }
                zip.closeEntry();
                if(written!=e.bytes||!hex(digest.digest()).equals(e.sha256))
                    throw new IOException("File changed while backing up: "+e.path);
                report(progress,"Backing up workspace · "+(i+1)+"/"+entries.size()+" files");
            }
            zip.finish();
        }finally{
            zip.close();
        }
    }

    private static void writeZipBytes(ZipOutputStream zip,String name,byte[] bytes)throws IOException{
        ZipEntry ze=new ZipEntry(name);
        ze.setTime(ZIP_TIME);
        zip.putNextEntry(ze);
        zip.write(bytes);
        zip.closeEntry();
    }

    // ---- restore ----

    static RestorePlan prepareRestore(File filesDir,InputStream source,BooleanSupplier cancelled,
            Consumer<String> progress)throws IOException {
        if(source==null)throw new IOException("No backup archive was provided.");
        Path root=filesDir.toPath().toAbsolutePath().normalize();
        if(!Files.isDirectory(root))throw new IOException("App storage is unavailable.");
        cleanupStagedRestores(root);
        if(hasExistingWorkspaceData(filesDir))
            throw new IOException("Restore requires an empty workspace. Existing models, datasets, checkpoints or index data were not changed.");
        Path stage=null;
        try{
            stage=Files.createTempDirectory(root,".workspace-restore-");
            Path stageFiles=Files.createDirectories(stage.resolve("files"));
            ZipInputStream zip=new ZipInputStream(new BufferedInputStream(source,65536));
            ZipEntry first=zip.getNextEntry();
            if(first==null||first.isDirectory()||!MANIFEST_NAME.equals(first.getName()))
                throw new IOException("Backup manifest is missing or is not the first archive member.");
            byte[] manifestBytes=readEntryLimited(zip,MAX_MANIFEST_BYTES,"Backup manifest",cancelled);
            JSONObject manifest;
            try{manifest=new JSONObject(new String(manifestBytes,StandardCharsets.UTF_8));}
            catch(JSONException e){throw new IOException("Backup manifest is not valid JSON.",e);}
            if(!SCHEMA.equals(manifest.optString("schema","")))
                throw new IOException("Unsupported backup schema version.");
            boolean includesModels=manifest.optBoolean("includes_models",true);
            JSONObject prefsMeta=manifest.optJSONObject("preferences");
            if(prefsMeta==null||!PREFS_NAME.equals(prefsMeta.optString("path","")))
                throw new IOException("Backup preferences entry is missing.");
            long prefsBytesExpected=requireBytes(prefsMeta,"bytes","preferences");
            if(prefsBytesExpected>MAX_PREFS_BYTES)throw new IOException("Backup preferences exceed the size limit.");
            String prefsSha=requireSha(prefsMeta,"sha256","preferences");

            JSONArray entries=manifest.optJSONArray("entries");
            if(entries==null)throw new IOException("Backup file inventory is missing.");
            if(entries.length()>MAX_ENTRIES)throw new IOException("Backup contains too many files.");
            LinkedHashMap<String,ArchiveEntry> expected=new LinkedHashMap<>();
            long total=prefsBytesExpected;
            for(int i=0;i<entries.length();i++){
                JSONObject item=entries.optJSONObject(i);
                if(item==null)throw new IOException("Backup file inventory is malformed.");
                String path=item.optString("path","");
                if(!safeArchivePath(path,includesModels))
                    throw new IOException("Backup contains an unsafe or unsupported member path: "+path);
                if(expected.containsKey(path))throw new IOException("Backup manifest contains a duplicate member: "+path);
                long bytes=requireBytes(item,"bytes",path);
                String sha=requireSha(item,"sha256",path);
                try{total=Math.addExact(total,bytes);}
                catch(ArithmeticException e){throw new IOException("Backup declared size overflows.",e);}
                if(total>MAX_TOTAL_BYTES)throw new IOException("Backup declared size exceeds the safety limit.");
                expected.put(path,new ArchiveEntry(path,bytes,sha));
            }
            long usable=filesDir.getUsableSpace();
            if(usable>0 && total>usable-RESERVE_BYTES)
                throw new IOException("Not enough free storage to restore this backup safely. Free space and try again.");

            byte[] prefsBytes=null;
            Set<String> seen=new HashSet<>();
            int count=0;
            byte[] buffer=new byte[65536];
            while(true){
                checkCancel(cancelled);
                ZipEntry ze=zip.getNextEntry();
                if(ze==null)break;
                if(ze.isDirectory())throw new IOException("Backup contains an unexpected directory entry.");
                String name=ze.getName();
                ArchiveEntry info=expected.get(name);
                if(info==null&&!PREFS_NAME.equals(name))
                    throw new IOException("Backup contains an unexpected member: "+name);
                if(!seen.add(name))throw new IOException("Backup contains a duplicate member: "+name);
                if(PREFS_NAME.equals(name)){
                    if(prefsBytesExpected>MAX_PREFS_BYTES)throw new IOException("Backup preferences exceed the size limit.");
                    prefsBytes=readEntryLimited(zip,prefsBytesExpected,"Workspace preferences",cancelled);
                    if(prefsBytes.length!=prefsBytesExpected||!sha256Bytes(prefsBytes).equals(prefsSha))
                        throw new IOException("Workspace preferences failed integrity verification.");
                }else{
                    Path dest=stageFiles.resolve(name.substring(FILES_PREFIX.length())).normalize();
                    if(!dest.startsWith(stageFiles))
                        throw new IOException("Backup member escapes the restore staging area.");
                    Path parent=dest.getParent();
                    if(parent!=null)Files.createDirectories(parent);
                    if(Files.exists(dest,LinkOption.NOFOLLOW_LINKS))
                        throw new IOException("Backup contains a duplicate member: "+name);
                    MessageDigest digest=digest();
                    long written=0;
                    try(OutputStream out=Files.newOutputStream(dest,StandardOpenOption.CREATE_NEW,StandardOpenOption.WRITE)){
                        int n;
                        while((n=zip.read(buffer))!=-1){
                            checkCancel(cancelled);
                            written+=n;
                            if(written>info.bytes)
                                throw new IOException("Backup member is larger than its manifest entry: "+name);
                            digest.update(buffer,0,n);
                            out.write(buffer,0,n);
                        }
                    }
                    if(written!=info.bytes)throw new IOException("Backup member size mismatch: "+name);
                    if(!hex(digest.digest()).equals(info.sha256))
                        throw new IOException("Backup member failed SHA-256 verification: "+name);
                }
                count++;
                report(progress,"Verifying backup · "+count+"/"+(expected.size()+1)+" items");
            }
            if(seen.size()!=expected.size()+1||prefsBytes==null)
                throw new IOException("Backup is missing one or more declared members.");
            JSONObject prefsDoc;
            try{prefsDoc=new JSONObject(new String(prefsBytes,StandardCharsets.UTF_8));}
            catch(JSONException e){throw new IOException("Workspace preferences are not valid JSON.",e);}
            LinkedHashMap<String,Object> decoded=decodePreferences(prefsDoc,filesDir);

            long excluded=0;
            JSONObject excludedObj=manifest.optJSONObject("excluded");
            JSONArray excludedArr=excludedObj==null?null:excludedObj.optJSONArray("models");
            if(excludedArr!=null)excluded=excludedArr.length();
            report(progress,"Backup verified · "+expected.size()+" files");
            return new RestorePlan(root,stage,decoded,expected.size(),total,excluded,includesModels,manifest);
        }catch(IOException e){
            deleteTree(stage);
            throw e;
        }catch(RuntimeException e){
            deleteTree(stage);
            throw new IOException("Backup validation failed: "+e.getMessage(),e);
        }
    }

    static void activateRestore(File filesDir,RestorePlan plan)throws IOException {
        if(plan==null)throw new IOException("No validated restore is available.");
        synchronized(plan){
            if(plan.state!=0)throw new IOException("Restore is no longer in the staged state.");
            Path root=filesDir.toPath().toAbsolutePath().normalize();
            if(!root.equals(plan.root))throw new IOException("Restore target changed.");
            if(hasExistingWorkspaceData(filesDir))
                throw new IOException("Restore requires an empty workspace. Existing files were not changed.");
            ArrayList<Path> moved=new ArrayList<>();
            try{
                for(String name:ROOTS){
                    Path src=plan.stage.resolve("files").resolve(name);
                    if(!Files.exists(src,LinkOption.NOFOLLOW_LINKS))continue;
                    Path dst=root.resolve(name);
                    if(Files.exists(dst,LinkOption.NOFOLLOW_LINKS)){
                        if(Files.isSymbolicLink(dst)||!Files.isDirectory(dst,LinkOption.NOFOLLOW_LINKS))
                            throw new IOException("Existing workspace path blocks restore: "+name);
                        try(java.util.stream.Stream<Path> stream=Files.list(dst)){
                            if(stream.findAny().isPresent())
                                throw new IOException("Existing workspace data blocks restore: "+name);
                        }
                        Files.delete(dst);
                    }
                    moveDirectory(src,dst);
                    moved.add(dst);
                }
            }catch(IOException e){
                for(Path dst:moved){
                    try{
                        Path src=plan.stage.resolve("files").resolve(dst.getFileName());
                        if(Files.exists(dst,LinkOption.NOFOLLOW_LINKS)){
                            if(Files.exists(src,LinkOption.NOFOLLOW_LINKS))deleteTree(src);
                            moveDirectory(dst,src);
                        }
                    }catch(Exception ignored){}
                }
                throw e;
            }
            plan.state=1;
        }
    }

    static void rollbackRestore(RestorePlan plan){
        if(plan==null)return;
        synchronized(plan){
            if(plan.state!=1)return;
            for(String name:ROOTS){
                try{
                    Path dst=plan.root.resolve(name);
                    Path src=plan.stage.resolve("files").resolve(name);
                    if(Files.exists(dst,LinkOption.NOFOLLOW_LINKS)&&!Files.exists(src,LinkOption.NOFOLLOW_LINKS)){
                        moveDirectory(dst,src);
                    }
                }catch(Exception ignored){}
            }
            deleteTree(plan.stage);
            plan.state=2;
        }
    }

    static void completeRestore(RestorePlan plan){
        if(plan==null)return;
        synchronized(plan){
            if(plan.state==1){
                deleteTree(plan.stage);
                plan.state=3;
            }
        }
    }

    static void discardRestore(RestorePlan plan){
        if(plan==null)return;
        synchronized(plan){
            if(plan.state==0)deleteTree(plan.stage);
            if(plan.state==0||plan.state==2)plan.state=2;
        }
    }

    static boolean hasExistingWorkspaceData(File filesDir){
        Path root=filesDir.toPath();
        for(String name:ROOTS){
            Path p=root.resolve(name);
            if(!Files.exists(p,LinkOption.NOFOLLOW_LINKS))continue;
            if(Files.isSymbolicLink(p)||!Files.isDirectory(p,LinkOption.NOFOLLOW_LINKS))return true;
            try(java.util.stream.Stream<Path> stream=Files.walk(p)){
                if(stream.skip(1).findAny().isPresent())return true;
            }catch(IOException e){
                return true;
            }
        }
        return false;
    }

    private static void cleanupStagedRestores(Path root){
        try(DirectoryStream<Path> stream=Files.newDirectoryStream(root,".workspace-restore-*")){
            for(Path p:stream){
                if(Files.isDirectory(p,LinkOption.NOFOLLOW_LINKS)&&!Files.isSymbolicLink(p))deleteTree(p);
            }
        }catch(IOException ignored){}
    }

    private static void moveDirectory(Path src,Path dst)throws IOException{
        try{Files.move(src,dst,StandardCopyOption.ATOMIC_MOVE);}
        catch(AtomicMoveNotSupportedException e){Files.move(src,dst);}
    }

    private static byte[] readEntryLimited(ZipInputStream zip,long max,String label,BooleanSupplier cancelled)
            throws IOException {
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        byte[] buffer=new byte[65536];
        long total=0;
        int n;
        while((n=zip.read(buffer))!=-1){
            checkCancel(cancelled);
            total+=n;
            if(total>max)throw new IOException(label+" exceeds its declared size.");
            out.write(buffer,0,n);
        }
        return out.toByteArray();
    }

    private static boolean safeArchivePath(String path,boolean includesModels){
        if(path==null||path.isEmpty()||path.length()>1024)return false;
        if(!path.startsWith(FILES_PREFIX))return false;
        if(path.indexOf('\\')>=0||path.indexOf(':')>=0)return false;
        String[] parts=path.split("/",-1);
        if(parts.length<3)return false;
        if(!"files".equals(parts[0]))return false;
        boolean rootAllowed=false;
        for(String allowed:ROOTS){
            if(allowed.equals(parts[1])){rootAllowed=true;break;}
        }
        if(!rootAllowed)return false;
        if(!includesModels&&"models".equals(parts[1]))return false;
        for(String part:parts){
            if(part.isEmpty()||part.length()>255||".".equals(part)||"..".equals(part))return false;
            for(int i=0;i<part.length();i++){
                char c=part.charAt(i);
                if(c==0||c=='\\'||c==':'||Character.isISOControl(c))return false;
            }
        }
        return true;
    }

    private static long requireBytes(JSONObject o,String key,String label)throws IOException{
        Object v=o.opt(key);
        if(!(v instanceof Number))throw new IOException("Backup manifest is missing a size for "+label+".");
        long n;
        try{n=((Number)v).longValue();}catch(Exception e){throw new IOException("Invalid size for "+label+".",e);}
        if(n<0)throw new IOException("Negative size in backup manifest for "+label+".");
        return n;
    }

    private static String requireSha(JSONObject o,String key,String label)throws IOException{
        String sha=o.optString(key,"");
        if(!isSha256(sha))throw new IOException("Backup manifest has an invalid SHA-256 for "+label+".");
        return sha;
    }

    private static boolean isSha256(String s){
        if(s==null||s.length()!=64)return false;
        for(int i=0;i<s.length();i++){
            char c=s.charAt(i);
            if(!((c>='0'&&c<='9')||(c>='a'&&c<='f')))return false;
        }
        return true;
    }

    // ---- preferences ----

    private static JSONObject encodePreferences(Map<String,?> preferences,String sourcePath)throws IOException{
        JSONObject values=new JSONObject();
        if(preferences!=null){
            for(Map.Entry<String,?> entry:preferences.entrySet()){
                String key=entry.getKey();
                if(key==null||key.isEmpty())continue;
                if(isDisallowedPreferenceKey(key))continue;
                Object value=entry.getValue();
                if(value==null)continue;
                try{
                    values.put(key,encodePreferenceValue(key,value,sourcePath));
                }catch(JSONException e){
                    throw new IOException("Workspace preference could not be encoded.",e);
                }
            }
        }
        try{return new JSONObject().put("format",PREFS_FORMAT).put("values",values);}
        catch(JSONException e){throw new IOException("Workspace preferences could not be encoded.",e);}
    }

    private static JSONObject encodePreferenceValue(String key,Object value,String sourcePath)
            throws IOException,JSONException {
        JSONObject out=new JSONObject();
        if(value instanceof Boolean){
            out.put("type","boolean").put("value",value);
        }else if(value instanceof Integer){
            out.put("type","int").put("value",value);
        }else if(value instanceof Long){
            out.put("type","long").put("value",value);
        }else if(value instanceof Float){
            out.put("type","float").put("value",((Float)value).doubleValue());
        }else if(value instanceof String){
            out.put("type","string").put("value",encodeString(key,(String)value,sourcePath));
        }else if(value instanceof Set){
            JSONArray set=new JSONArray();
            for(Object item:(Set<?>)value){
                if(!(item instanceof String))throw new IOException("Unsupported string-set preference value.");
                set.put(rewritePortable((String)item,sourcePath));
            }
            out.put("type","string_set").put("value",set);
        }else{
            throw new IOException("Unsupported workspace preference type.");
        }
        return out;
    }

    private static String encodeString(String key,String value,String sourcePath)throws IOException{
        if("trainingConfig".equals(key)||"active".equals(key)||key.startsWith("model:")){
            try{
                JSONObject config=new JSONObject(value);
                if("trainingConfig".equals(key))config.put("exportTree","");
                Object rewritten=rewritePortableJson(config,sourcePath);
                return rewritten.toString();
            }catch(JSONException e){
                if("trainingConfig".equals(key))return rewritePortable(value,sourcePath);
            }
        }
        String out=rewritePortable(value,sourcePath);
        if(out.contains(PORTABLE_PREFIX))out=out.replace('\\','/');
        return out;
    }

    private static LinkedHashMap<String,Object> decodePreferences(JSONObject doc,File targetFilesDir)
            throws IOException {
        if(!PREFS_FORMAT.equals(doc.optString("format","")))
            throw new IOException("Unsupported workspace preference format.");
        JSONObject values=doc.optJSONObject("values");
        if(values==null)throw new IOException("Workspace preferences are malformed.");
        String targetPath=targetFilesDir.toPath().toAbsolutePath().normalize().toString();
        LinkedHashMap<String,Object> out=new LinkedHashMap<>();
        try{
            Iterator<String> it=values.keys();
            while(it.hasNext()){
                String key=it.next();
                if(key==null||key.isEmpty()||key.length()>256||isDisallowedPreferenceKey(key))
                    throw new IOException("Backup contains a disallowed preference key.");
                JSONObject encoded=values.optJSONObject(key);
                if(encoded==null)throw new IOException("Workspace preference entry is malformed.");
                String type=encoded.optString("type","");
                Object raw=encoded.opt("value");
                Object value;
                switch(type){
                    case "boolean":
                        if(!(raw instanceof Boolean))throw new IOException("Invalid boolean preference.");
                        value=raw;break;
                    case "int":
                        if(!(raw instanceof Number))throw new IOException("Invalid integer preference.");
                        value=((Number)raw).intValue();break;
                    case "long":
                        if(!(raw instanceof Number))throw new IOException("Invalid long preference.");
                        value=((Number)raw).longValue();break;
                    case "float":
                        if(!(raw instanceof Number))throw new IOException("Invalid float preference.");
                        value=((Number)raw).floatValue();break;
                    case "string":
                        if(!(raw instanceof String))throw new IOException("Invalid string preference.");
                        value=decodeString(key,(String)raw,targetPath);break;
                    case "string_set":{
                        if(!(raw instanceof JSONArray))throw new IOException("Invalid string-set preference.");
                        JSONArray array=(JSONArray)raw;
                        LinkedHashSet<String> set=new LinkedHashSet<>();
                        for(int i=0;i<array.length();i++){
                            Object item=array.get(i);
                            if(!(item instanceof String))throw new IOException("Invalid string-set preference item.");
                            set.add(expandPortable((String)item,targetPath));
                        }
                        value=set;break;
                    }
                    default: throw new IOException("Unsupported workspace preference type: "+type);
                }
                out.put(key,value);
            }
        }catch(JSONException e){
            throw new IOException("Workspace preferences could not be decoded.",e);
        }
        return out;
    }

    private static String decodeString(String key,String value,String targetPath)throws IOException{
        if("trainingConfig".equals(key)||"active".equals(key)||key.startsWith("model:")){
            try{
                JSONObject config=new JSONObject(value);
                if("trainingConfig".equals(key))config.put("exportTree","");
                Object rewritten=expandPortableJson(config,targetPath);
                return rewritten.toString();
            }catch(JSONException e){
                if("trainingConfig".equals(key))throw new IOException("Restored training configuration is malformed.",e);
            }
        }
        return expandPortable(value,targetPath);
    }

    private static boolean isDisallowedPreferenceKey(String key){
        for(String exact:DISALLOWED_KEYS)if(exact.equals(key))return true;
        String lower=key.toLowerCase(Locale.ROOT);
        for(String part:SENSITIVE_KEY_PARTS)if(lower.contains(part))return true;
        return false;
    }

    private static String rewritePortable(String value,String sourcePath){
        if(value==null||value.isEmpty()||sourcePath==null||sourcePath.isEmpty())return value;
        String out=value;
        String[] prefixes={sourcePath,sourcePath.replace('\\','/'),sourcePath.replace('/','\\')};
        String tokenSlash=PORTABLE_PREFIX+"/";
        for(String prefix:prefixes){
            out=out.replace(prefix+"/",tokenSlash).replace(prefix+"\\",tokenSlash);
        }
        for(String prefix:prefixes)out=out.replace(prefix,PORTABLE_PREFIX);
        return out;
    }

    private static String expandPortable(String value,String targetPath){
        if(value==null||value.isEmpty()||targetPath==null||targetPath.isEmpty())return value;
        String separator=File.separator;
        String targetWithSeparator=targetPath.endsWith(separator)?targetPath:targetPath+separator;
        return value.replace(PORTABLE_PREFIX+"/",targetWithSeparator).replace(PORTABLE_PREFIX,targetPath);
    }

    private static Object rewritePortableJson(Object value,String sourcePath)throws JSONException{
        if(value instanceof String){
            String rewritten=rewritePortable((String)value,sourcePath);
            if(rewritten.contains(PORTABLE_PREFIX))rewritten=rewritten.replace('\\','/');
            return rewritten;
        }
        if(value instanceof JSONObject){
            JSONObject obj=(JSONObject)value;
            ArrayList<String> keys=new ArrayList<>();
            Iterator<String> it=obj.keys();
            while(it.hasNext())keys.add(it.next());
            for(String key:keys){
                Object item=obj.opt(key);
                if(item!=null&&item!=JSONObject.NULL)obj.put(key,rewritePortableJson(item,sourcePath));
            }
            return obj;
        }
        if(value instanceof JSONArray){
            JSONArray array=(JSONArray)value;
            for(int i=0;i<array.length();i++){
                Object item=array.opt(i);
                if(item!=null&&item!=JSONObject.NULL)array.put(i,rewritePortableJson(item,sourcePath));
            }
            return array;
        }
        return value;
    }

    private static Object expandPortableJson(Object value,String targetPath)throws JSONException{
        if(value instanceof String)return expandPortable((String)value,targetPath);
        if(value instanceof JSONObject){
            JSONObject obj=(JSONObject)value;
            ArrayList<String> keys=new ArrayList<>();
            Iterator<String> it=obj.keys();
            while(it.hasNext())keys.add(it.next());
            for(String key:keys){
                Object item=obj.opt(key);
                if(item!=null&&item!=JSONObject.NULL)obj.put(key,expandPortableJson(item,targetPath));
            }
            return obj;
        }
        if(value instanceof JSONArray){
            JSONArray array=(JSONArray)value;
            for(int i=0;i<array.length();i++){
                Object item=array.opt(i);
                if(item!=null&&item!=JSONObject.NULL)array.put(i,expandPortableJson(item,targetPath));
            }
            return array;
        }
        return value;
    }

    // ---- helpers ----

    private static void checkCancel(BooleanSupplier cancelled)throws CancelledException{
        if(cancelled!=null&&cancelled.getAsBoolean())throw new CancelledException("Workspace operation cancelled.");
    }

    private static void report(Consumer<String> progress,String message){
        if(progress!=null)progress.accept(message);
    }

    private static long safeAdd(long a,long b)throws IOException{
        try{return Math.addExact(a,b);}
        catch(ArithmeticException e){throw new IOException("Workspace size overflows.",e);}
    }

    private static MessageDigest digest()throws IOException{
        try{return MessageDigest.getInstance("SHA-256");}
        catch(NoSuchAlgorithmException e){throw new IOException("SHA-256 unavailable.",e);}
    }

    private static String sha256Bytes(byte[] bytes)throws IOException{
        return hex(digest().digest(bytes));
    }

    private static String sha256File(Path file,BooleanSupplier cancelled)throws IOException{
        MessageDigest digest=digest();
        byte[] buffer=new byte[65536];
        try(InputStream in=Files.newInputStream(file,LinkOption.NOFOLLOW_LINKS)){
            int n;
            while((n=in.read(buffer))!=-1){
                checkCancel(cancelled);
                digest.update(buffer,0,n);
            }
        }
        return hex(digest.digest());
    }

    private static String hex(byte[] bytes){
        StringBuilder out=new StringBuilder(bytes.length*2);
        for(byte b:bytes){
            int v=b&0xff;
            if(v<16)out.append('0');
            out.append(Integer.toHexString(v));
        }
        return out.toString();
    }

    static void deleteTree(Path root){
        if(root==null)return;
        try(java.util.stream.Stream<Path> tree=Files.walk(root)){
            tree.sorted(Comparator.reverseOrder()).forEach(p->{
                try{Files.deleteIfExists(p);}catch(IOException ignored){}
            });
        }catch(IOException ignored){}
    }
}
