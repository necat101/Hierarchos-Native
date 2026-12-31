# Backup, restore and signing migration guide

This guide explains how to protect your Hierarchos Studio work on Android and
how to move it to a production-signed installation. The same information
applies when moving to a new phone.

## What a workspace backup preserves

Settings → **Local data** offers:

- **Back up workspace with models** — includes imported or downloaded base
  models, datasets, checkpoints, adapters, settings, training configuration,
  Hugging Face index metadata and conversations.
- **Back up workspace without models** — preserves the same work but leaves out
  base models. This makes a much smaller backup; re-import or re-download the
  base models after restore. Checkpoints and adapters are still included.

Every file in the backup has its size and SHA-256 recorded in a versioned
manifest (`hierarchos-workspace-backup-v1`). Paths inside the archive are
relative; app-private paths use a portable `@FILES@` token and are remapped to
the restored installation.

## What is not preserved

- Account credentials, authentication tokens and signing keys are never
  included.
- Transient job state (an active job or queued work) is not resumed.
- Caches and temporary files are excluded.
- Android Storage Access Framework permissions are not transferable. After a
  restore, select the output folder again on Training.

A backup does not include the installed app itself. Keep the APK or release
bundle you used, or install the owner-signed build after restoring.

## Create and verify a backup

1. Finish or stop any active job and wait for it to reach a safe boundary.
2. Open **Settings → Local data** and choose **Back up workspace with models**
   (recommended when you have enough storage) or **Back up workspace without
   models**.
3. Pick a new destination file in the Android system picker. Do not overwrite an
   existing document; Studio refuses a destination that already contains data.
4. Wait for the backed-up message; it reports file count, size and whether base
   models were included. Backup progress appears in the status area.
5. **Verify before you remove anything.** Studio verifies the schema and every
   SHA-256 during restore, into private staging, before activation. To verify
   the archive now, restore it into a fresh installation (a second device or a
   freshly installed app with no workspace data). A corrupt, truncated,
   incompatible or incomplete archive is rejected before any existing state is
   changed.

Do not uninstall the existing app or clear its data until you have a backup
that you have verified this way.

## Restore on the same or a new installation

Restore requires an **empty file workspace**. It never overwrites existing
models, datasets, checkpoints, adapters or index files. If the workspace already
has data, restore refuses and leaves it unchanged.

1. Install the app (same or new device). If this is a new installation, do not
   import models or start training yet.
2. Open **Settings → Local data → Restore workspace backup**.
3. Read the confirmation, choose **Choose backup**, and pick the backup ZIP.
4. Studio checks the archive schema, member names, sizes and every SHA-256 into
   private staging. If the check passes, it activates the workspace and replaces
   app preferences from the backup. If it fails or you cancel, staged files are
   discarded and the existing workspace is unchanged.
5. After a successful restore, open **Training** and choose the output folder
   again. The backup reports that output-folder permission must be selected
   again.
6. If base models were excluded, re-import or re-download them. Saved
   checkpoints and adapters still refer to the same base model identity; select
   the matching base model before using them.
7. Open **Chat** to confirm generation works, then open **Training** and resume
   from the latest checkpoint to confirm training continuation works.

If a restore is interrupted, the incomplete staging is not activated. Reopen
the app, confirm your existing data is intact, and repeat the restore.

## Moving from a development-signed build to a production-signed build

Android installs updates only when the signing key matches. A production-signed
APK cannot upgrade a debug-signed development build in place; Android requires
replacing the app. Do this carefully:

1. Create a workspace backup (with or without models — include models if you
   rely on the existing copies) and **verify it by restoring into a fresh
   installation or second device** before touching the existing app.
2. Keep the backup ZIP somewhere safe outside the phone as well.
3. Install the owner-signed production APK. On a device with the debug-signed
   build, Android may require uninstalling the old build first. Only do this
   after step 1 has succeeded and the backup is verified.
4. Open the production app (fresh, empty workspace) and restore the verified
   backup as described above.
5. Reselect the output folder and confirm that models, conversations,
   checkpoints, adapters and training configuration are present.

Do not use "Clear data" on the old app as a substitute for a verified backup.
Do not install a production-signed APK over a debug-signed build and expect
existing data to remain; the signing identity differs.

## Backup troubleshooting

- **"Destination already contains data"** — choose a new file name or folder.
  Studio never overwrites an existing document.
- **"Existing workspace data is present"** — restore requires a fresh workspace.
  Use a fresh installation or second device; do not delete your current data to
  force a restore unless you already have a verified backup.
- **"Corrupt backup" / digest or archive rejection** — the backup is incomplete
  or damaged. Use another copy; the existing workspace was not changed.
- **"Incompatible archive"** — the ZIP is not a `hierarchos-workspace-backup-v1`
  archive. Choose the ZIP created by Studio's backup action.
- **Output folder not writable after restore** — choose the folder again on
  Training; Storage Access Framework permissions are intentionally not backed
  up.
- **Not enough storage** — free space and retry. Restore stages the archive
  before activation and refuses to start without room.
