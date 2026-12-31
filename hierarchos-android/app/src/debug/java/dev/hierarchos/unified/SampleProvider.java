package dev.hierarchos.unified;

import android.content.*;
import android.database.*;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import java.io.*;
import java.util.List;

/** Read-only, non-exported fixtures for exercising the real picker result handlers. */
public final class SampleProvider extends ContentProvider {
    @Override public boolean onCreate(){return true;}
    private File file(Uri uri) {
        List<String> path=uri.getPathSegments();
        if(path.isEmpty() || path.size()>4) throw new IllegalArgumentException("Unknown test fixture");
        if(path.get(0).matches("[a-f0-9]{12}")) {
            if(path.size()!=2 ||
                    !List.of("config.json","hierarchos_rust_config.json","tokenizer.json","tokenizer_config.json","model.safetensors","sample.txt","dataset.jsonl","adapter.zip").contains(path.get(1)))
                throw new IllegalArgumentException("Unknown test fixture");
        } else {
            // Checks-build fixtures staged under cache/samples: every segment
            // must be a flat, safe member name; canonical path containment is
            // enforced below.
            for(String segment:path) {
                if(segment.isEmpty() || segment.equals(".") || segment.equals("..") || segment.length()>128
                        || !segment.matches("[A-Za-z0-9._-]+"))
                    throw new IllegalArgumentException("Unknown test fixture");
            }
        }
        File root=new File(getContext().getCacheDir(),"samples/"+String.join("/",path));
        try {
            File canonicalRoot=new File(getContext().getCacheDir(),"samples").getCanonicalFile();
            File canonical=root.getCanonicalFile();
            if(!canonical.getPath().startsWith(canonicalRoot.getPath()+File.separator))
                throw new IllegalArgumentException("Unknown test fixture");
            return canonical;
        } catch(IOException e) {
            throw new IllegalArgumentException("Unknown test fixture",e);
        }
    }
    @Override public Cursor query(Uri uri,String[] projection,String selection,String[] args,String order) {
        MatrixCursor cursor=new MatrixCursor(new String[]{OpenableColumns.DISPLAY_NAME});
        cursor.addRow(new Object[]{file(uri).getName()});
        return cursor;
    }
    @Override public ParcelFileDescriptor openFile(Uri uri,String mode) throws FileNotFoundException {
        if(!"r".equals(mode))throw new FileNotFoundException();
        return ParcelFileDescriptor.open(file(uri),ParcelFileDescriptor.MODE_READ_ONLY);
    }
    @Override public String getType(Uri uri){return "application/octet-stream";}
    @Override public Uri insert(Uri uri,ContentValues values){throw new UnsupportedOperationException();}
    @Override public int update(Uri uri,ContentValues v,String s,String[] a){throw new UnsupportedOperationException();}
    @Override public int delete(Uri uri,String s,String[] a){throw new UnsupportedOperationException();}
}
