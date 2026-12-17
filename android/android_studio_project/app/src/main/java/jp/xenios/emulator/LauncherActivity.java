package jp.xenios.emulator;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.AssetManager;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.view.View;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;

public class LauncherActivity extends Activity {
    private static final int REQUEST_OPEN_GPU_TRACE_VIEWER = 0;
    private static final int REQUEST_PICK_GAME = 1;
    private static final String PREFS_NAME = "xenios_launcher";
    private static final String PREF_LAST_GAME_PATH = "last_game_path";
    private static final String PREF_PROFILE_BOOTSTRAPPED = "profile_bootstrapped";
    private static final String DEFAULT_PROFILE_ASSET = "xenios_android_default_profile.txt";
    private static final String DEFAULT_PROFILE_FILENAME = "xenios_android_profile.txt";

    private Button launchGameButton;
    private Button chooseGameButton;
    private Button frameLimitButton;
    private Button shadingButton;
    private List<File> installedGames = new ArrayList<>();
    private int scanGeneration;
    private Button createCheckpointSnapshotButton;
    private Button restoreCheckpointSnapshotButton;
    private TextView gamePathView;
    private TextView statusView;
    private TextView checkpointStatusView;
    private String detectedGamePath;
    private boolean checkpointOperationRunning;
    private volatile boolean gameImportRunning;

    @Override
    protected void onCreate(final Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        setContentView(R.layout.activity_launcher);
        launchGameButton = findViewById(R.id.launch_game_button);
        chooseGameButton = findViewById(R.id.choose_game_button);
        frameLimitButton = findViewById(R.id.frame_limit_button);
        chooseGameButton.setOnClickListener(view -> chooseGame());
        shadingButton = findViewById(R.id.shading_button);
        frameLimitButton.setOnClickListener(view -> chooseVideoSetting(
                GameVideoSetting.FRAME_LIMIT, R.string.launcher_limit_dialog,
                R.array.launcher_frame_limits));
        shadingButton.setOnClickListener(view -> chooseVideoSetting(
                GameVideoSetting.SHADING, R.string.launcher_shading_dialog,
                R.array.launcher_shading_modes));
        gamePathView = findViewById(R.id.launcher_game_path);
        statusView = findViewById(R.id.launcher_status);
        configureCheckpointPanel();
        ensureDefaultProfileInstalled();
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshDetectedGame();
        refreshCheckpointPanel();
    }

    @Override
    protected void onActivityResult(
            final int requestCode, final int resultCode, final Intent data) {
        if (requestCode == REQUEST_OPEN_GPU_TRACE_VIEWER && resultCode == RESULT_OK) {
            final Uri uri = data.getData();
            if (uri != null) {
                final Intent gpuTraceViewerIntent = new Intent(this, GpuTraceViewerActivity.class);
                final Bundle gpuTraceViewerLaunchArguments = new Bundle();
                gpuTraceViewerLaunchArguments.putString("target_trace_file", uri.toString());
                gpuTraceViewerIntent.putExtra(
                        WindowedAppActivity.EXTRA_CVARS, gpuTraceViewerLaunchArguments);
                startActivity(gpuTraceViewerIntent);
            }
            return;
        }

        if (requestCode == REQUEST_PICK_GAME && resultCode == RESULT_OK && data != null) {
            final Uri uri = data.getData();
            if (uri != null) {
                importPickedGame(uri);
            }
        }
    }

    public void onLaunchGpuTraceViewerClick(final View view) {
        final Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("application/octet-stream");
        startActivityForResult(intent, REQUEST_OPEN_GPU_TRACE_VIEWER);
    }

    public void onPickGameClick(final View view) {
        if (gameImportRunning || checkpointOperationRunning) {
            return;
        }
        final Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, REQUEST_PICK_GAME);
    }

    public void onLaunchWindowDemoClick(final View view) {
        startActivity(new Intent(this, WindowDemoActivity.class));
    }

    public void onLaunchDetectedGameClick(final View view) {
        if (detectedGamePath == null || checkpointOperationRunning || gameImportRunning) {
            return;
        }
        HaloCheckpointSnapshotManager.markEmulatorStartedInThisProcess();
        refreshCheckpointPanel();
        rememberLastGamePath(detectedGamePath);
        final Intent emulatorIntent = new Intent(this, EmulatorActivity.class);
        emulatorIntent.putExtra(
                WindowedAppActivity.EXTRA_CVARS, buildEmulatorLaunchArguments(detectedGamePath));
        startActivity(emulatorIntent);
    }

    public void onRescanGamesClick(final View view) {
        refreshDetectedGame();
    }

    private void chooseGame() {
        final List<File> games = installedGames;
        final String[] labels = new String[games.size()];
        int selected = -1;
        for (int i = 0; i < games.size(); ++i) {
            final File game = games.get(i);
            labels[i] = game.getName() + "\n" + game.getParent();
            if (game.getAbsolutePath().equals(detectedGamePath)) {
                selected = i;
            }
        }
        new AlertDialog.Builder(this)
                .setTitle(R.string.launcher_choose_game)
                .setSingleChoiceItems(labels, selected, (dialog, index) -> {
                    rememberLastGamePath(games.get(index).getAbsolutePath());
                    showSelectedGame();
                    dialog.dismiss();
                })
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    private int videoIndex(GameVideoSetting option, String path) {
        return option.indexOf(getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .getInt(option.key(path), -1));
    }

    private int videoValue(GameVideoSetting option, String path) {
        return option.valueAt(videoIndex(option, path));
    }

    private void chooseVideoSetting(GameVideoSetting option, int title, int choices) {
        final String game = detectedGamePath;
        if (game == null) {
            return;
        }
        new AlertDialog.Builder(this)
                .setTitle(title)
                .setSingleChoiceItems(choices, videoIndex(option, game), (dialog, index) -> {
                    getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit()
                            .putInt(option.key(game), option.valueAt(index)).apply();
                    showSelectedGame();
                    dialog.dismiss();
                })
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    public void onCreateCheckpointSnapshotClick(final View view) {
        if (!BuildConfig.DEBUG || !checkpointActionsAllowed()) {
            showCheckpointError(getString(R.string.checkpoint_restart_required));
            return;
        }
        new AlertDialog.Builder(this)
                .setTitle(R.string.checkpoint_create_title)
                .setMessage(R.string.checkpoint_create_confirmation)
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(
                        R.string.checkpoint_create_button,
                        (dialog, which) -> createCheckpointSnapshot())
                .show();
    }

    public void onRestoreCheckpointSnapshotClick(final View view) {
        if (!BuildConfig.DEBUG || !checkpointActionsAllowed()) {
            showCheckpointError(getString(R.string.checkpoint_restart_required));
            return;
        }
        final List<HaloCheckpointSnapshotManager.SnapshotInfo> snapshots =
                HaloCheckpointSnapshotManager.listSnapshots(getFilesDir());
        if (snapshots.isEmpty()) {
            showCheckpointError(getString(R.string.checkpoint_no_snapshots));
            return;
        }

        final String[] labels = new String[snapshots.size()];
        for (int index = 0; index < snapshots.size(); ++index) {
            final HaloCheckpointSnapshotManager.SnapshotInfo snapshot = snapshots.get(index);
            labels[index] = getString(
                    R.string.checkpoint_snapshot_label,
                    snapshot.id,
                    snapshot.sha256.substring(0, 12));
        }
        new AlertDialog.Builder(this)
                .setTitle(R.string.checkpoint_restore_choose_title)
                .setItems(
                        labels,
                        (dialog, which) -> confirmRestoreCheckpointSnapshot(snapshots.get(which)))
                .setNegativeButton(android.R.string.cancel, null)
                .show();
    }

    private void configureCheckpointPanel() {
        final View panel = findViewById(R.id.debug_checkpoint_panel);
        if (!BuildConfig.DEBUG) {
            panel.setVisibility(View.GONE);
            return;
        }
        panel.setVisibility(View.VISIBLE);
        createCheckpointSnapshotButton = findViewById(R.id.create_checkpoint_snapshot_button);
        restoreCheckpointSnapshotButton = findViewById(R.id.restore_checkpoint_snapshot_button);
        checkpointStatusView = findViewById(R.id.checkpoint_snapshot_status);
        refreshCheckpointPanel();
    }

    private void refreshCheckpointPanel() {
        if (!BuildConfig.DEBUG || checkpointStatusView == null) {
            return;
        }
        final boolean allowed = checkpointActionsAllowed();
        final boolean hasAutosave =
                HaloCheckpointSnapshotManager.hasAutosave(getFilesDir());
        final List<HaloCheckpointSnapshotManager.SnapshotInfo> snapshots =
                HaloCheckpointSnapshotManager.listSnapshots(getFilesDir());
        createCheckpointSnapshotButton.setEnabled(allowed && hasAutosave);
        restoreCheckpointSnapshotButton.setEnabled(
                allowed && hasAutosave && !snapshots.isEmpty());
        if (!allowed) {
            checkpointStatusView.setText(R.string.checkpoint_restart_required);
        } else if (!hasAutosave) {
            checkpointStatusView.setText(R.string.checkpoint_autosave_missing);
        } else {
            checkpointStatusView.setText(
                    getString(R.string.checkpoint_ready_status, snapshots.size()));
        }
    }

    private boolean checkpointActionsAllowed() {
        return !checkpointOperationRunning
                && HaloCheckpointSnapshotManager.isCheckpointAccessAllowed();
    }

    private void createCheckpointSnapshot() {
        beginCheckpointOperation();
        new Thread(() -> {
            try {
                final HaloCheckpointSnapshotManager.SnapshotInfo snapshot =
                        HaloCheckpointSnapshotManager.createSnapshot(
                                getFilesDir(), "user-confirmed stable checkpoint");
                runOnUiThread(() -> finishCheckpointOperation(
                        getString(
                                R.string.checkpoint_create_success,
                                snapshot.id,
                                snapshot.sha256.substring(0, 12))));
            } catch (final Exception e) {
                runOnUiThread(() -> finishCheckpointOperation(
                        getString(R.string.checkpoint_operation_failed, e.getMessage())));
            }
        }, "Halo checkpoint snapshot").start();
    }

    private void confirmRestoreCheckpointSnapshot(
            final HaloCheckpointSnapshotManager.SnapshotInfo snapshot) {
        new AlertDialog.Builder(this)
                .setTitle(R.string.checkpoint_restore_title)
                .setMessage(getString(R.string.checkpoint_restore_confirmation, snapshot.id))
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(
                        R.string.checkpoint_restore_button,
                        (dialog, which) -> restoreCheckpointSnapshot(snapshot))
                .show();
    }

    private void restoreCheckpointSnapshot(
            final HaloCheckpointSnapshotManager.SnapshotInfo snapshot) {
        beginCheckpointOperation();
        new Thread(() -> {
            try {
                final HaloCheckpointSnapshotManager.RestoreResult result =
                        HaloCheckpointSnapshotManager.restoreSnapshot(
                                getFilesDir(), snapshot.id);
                runOnUiThread(() -> finishCheckpointOperation(
                        getString(
                                R.string.checkpoint_restore_success,
                                result.restoredSnapshot.id,
                                result.recoverySnapshot.id)));
            } catch (final Exception e) {
                runOnUiThread(() -> finishCheckpointOperation(
                        getString(R.string.checkpoint_operation_failed, e.getMessage())));
            }
        }, "Halo checkpoint restore").start();
    }

    private void beginCheckpointOperation() {
        checkpointOperationRunning = true;
        disableGameControls();
        createCheckpointSnapshotButton.setEnabled(false);
        restoreCheckpointSnapshotButton.setEnabled(false);
        checkpointStatusView.setText(R.string.checkpoint_operation_running);
    }

    private void finishCheckpointOperation(final String message) {
        checkpointOperationRunning = false;
        refreshDetectedGame();
        refreshCheckpointPanel();
        checkpointStatusView.setText(message);
        Toast.makeText(this, message, Toast.LENGTH_LONG).show();
    }

    private void showCheckpointError(final String message) {
        checkpointStatusView.setText(message);
        Toast.makeText(this, message, Toast.LENGTH_LONG).show();
    }

    private void importPickedGame(final Uri uri) {
        if (gameImportRunning) {
            return;
        }
        final File gamesDir = getExternalFilesDir("games");
        if (gamesDir == null) {
            Toast.makeText(this, R.string.launcher_import_failed, Toast.LENGTH_LONG).show();
            return;
        }
        gamesDir.mkdirs();

        final File destination;
        final File tempDestination;
        try {
            destination = GameFileScanner.importDestination(gamesDir, queryDisplayName(uri));
            tempDestination = File.createTempFile("xenios-", ".part", gamesDir);
        } catch (java.io.IOException | SecurityException e) {
            Toast.makeText(this, getString(R.string.launcher_import_failed_with_reason,
                    e.getMessage()), Toast.LENGTH_LONG).show();
            return;
        }
        final String fileName = destination.getName();

        gameImportRunning = true;
        disableGameControls();
        updateStatusViews("Importing " + fileName + "...", destination.getAbsolutePath());

        new Thread(() -> {
            try {
                try (InputStream inputStream = getContentResolver().openInputStream(uri);
                     OutputStream outputStream = new FileOutputStream(tempDestination)) {
                    if (inputStream == null) {
                        throw new IllegalStateException("Unable to open selected file.");
                    }
                    final byte[] buffer = new byte[1024 * 1024];
                    long copiedBytes = 0;
                    long lastUiUpdateMs = 0;
                    int read;
                    while ((read = inputStream.read(buffer)) >= 0) {
                        if (read == 0) {
                            continue;
                        }
                        outputStream.write(buffer, 0, read);
                        copiedBytes += read;
                        final long nowMs = android.os.SystemClock.elapsedRealtime();
                        if (nowMs - lastUiUpdateMs >= 500L) {
                            lastUiUpdateMs = nowMs;
                            final long copiedMb = copiedBytes >> 20;
                            runOnUiThread(() -> {
                                if (!isFinishing() && !isDestroyed()) {
                                    statusView.setText("Importing " + fileName + " (" + copiedMb + " MB)...");
                                }
                            });
                        }
                    }
                    outputStream.flush();
                }
                GameFileScanner.finishImport(tempDestination, destination);
                rememberLastGamePath(destination.getAbsolutePath());
                runOnUiThread(() -> {
                    gameImportRunning = false;
                    if (!isFinishing() && !isDestroyed()) {
                        Toast.makeText(
                                this,
                                getString(R.string.launcher_import_success, destination.getAbsolutePath()),
                                Toast.LENGTH_LONG).show();
                        refreshDetectedGame();
                    }
                });
            } catch (final Exception e) {
                if (tempDestination.exists()) {
                    tempDestination.delete();
                }
                runOnUiThread(() -> {
                    gameImportRunning = false;
                    if (!isFinishing() && !isDestroyed()) {
                        Toast.makeText(
                                this,
                                getString(R.string.launcher_import_failed_with_reason, e.getMessage()),
                                Toast.LENGTH_LONG).show();
                        refreshDetectedGame();
                    }
                });
            }
        }, "XeniOS game import").start();
    }

    private void ensureDefaultProfileInstalled() {
        final SharedPreferences prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        if (prefs.getBoolean(PREF_PROFILE_BOOTSTRAPPED, false)) {
            return;
        }

        final File profileDestination = new File(getFilesDir(), DEFAULT_PROFILE_FILENAME);
        if (profileDestination.exists()) {
            prefs.edit().putBoolean(PREF_PROFILE_BOOTSTRAPPED, true).apply();
            return;
        }

        try {
            final AssetManager assets = getAssets();
            try (InputStream inputStream = assets.open(DEFAULT_PROFILE_ASSET);
                 OutputStream outputStream = new FileOutputStream(profileDestination)) {
                final byte[] buffer = new byte[8192];
                int read;
                while ((read = inputStream.read(buffer)) >= 0) {
                    if (read == 0) {
                        continue;
                    }
                    outputStream.write(buffer, 0, read);
                }
                outputStream.flush();
            }
            prefs.edit().putBoolean(PREF_PROFILE_BOOTSTRAPPED, true).apply();
        } catch (final Exception ignored) {
            // Native defaults still apply if asset copy fails.
        }
    }

    private void rememberLastGamePath(final String gamePath) {
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .edit()
                .putString(PREF_LAST_GAME_PATH, gamePath)
                .apply();
    }

    private String queryDisplayName(final Uri uri) {
        Cursor cursor = null;
        try {
            cursor = getContentResolver().query(uri, null, null, null, null);
            if (cursor != null && cursor.moveToFirst()) {
                final int nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (nameIndex >= 0) {
                    return cursor.getString(nameIndex);
                }
            }
        } finally {
            if (cursor != null) {
                cursor.close();
            }
        }
        final String lastSegment = uri.getLastPathSegment();
        if (lastSegment == null) {
            return null;
        }
        final int slashIndex = lastSegment.lastIndexOf('/');
        if (slashIndex >= 0 && slashIndex + 1 < lastSegment.length()) {
            return lastSegment.substring(slashIndex + 1);
        }
        return lastSegment;
    }

    private Bundle buildEmulatorLaunchArguments(final String targetPath) {
        final File storageRoot = getFilesDir();
        final File contentRoot = new File(storageRoot, "content");
        final Bundle launchArguments = new Bundle();
        contentRoot.mkdirs();

        launchArguments.putString("target", targetPath);
        launchArguments.putString("storage_root", storageRoot.getAbsolutePath());
        launchArguments.putString("content_root", contentRoot.getAbsolutePath());
        launchArguments.putString("cache_root", getCacheDir().getAbsolutePath());
        launchArguments.putString("apu", "opensl");
        launchArguments.putString("gpu", "vulkan");
        launchArguments.putString("hid", "nop");
        launchArguments.putBoolean("discord", false);
        launchArguments.putBoolean("a64_fail_fast_on_access_violation", false);
        launchArguments.putBoolean("log_undefined_extern_args", true);
        final int limit = videoValue(GameVideoSetting.FRAME_LIMIT, targetPath);
        if (limit >= 0) {
            launchArguments.putLong("framerate_limit", limit);
        }
        final int shading = videoValue(GameVideoSetting.SHADING, targetPath);
        if (shading >= 0) {
            launchArguments.putInt("vulkan_coarse_shading", shading);
        }
        if (isProbablyEmulator()) {
            launchArguments.putBoolean("async_shader_compilation", false);
            launchArguments.putInt("vulkan_pipeline_creation_threads", 1);
            launchArguments.putString("xma_decoder", "old");
        }
        return launchArguments;
    }

    private void disableGameControls() {
        ++scanGeneration;
        launchGameButton.setEnabled(false);
        chooseGameButton.setEnabled(false);
        frameLimitButton.setEnabled(false);
        shadingButton.setEnabled(false);
    }

    private void refreshDetectedGame() {
        if (gameImportRunning || checkpointOperationRunning) {
            return;
        }
        disableGameControls();
        final int generation = scanGeneration;
        ensureGameDirectories();
        final List<File> roots = getCandidateRoots();
        new Thread(() -> {
            final List<File> games = GameFileScanner.findGames(roots);
            runOnUiThread(() -> {
                if (generation == scanGeneration && !isFinishing() && !isDestroyed()) {
                    installedGames = games;
                    showSelectedGame();
                }
            });
        }, "XeniOS game scan").start();
    }

    private void showSelectedGame() {
        final String rememberedPath = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .getString(PREF_LAST_GAME_PATH, null);
        final File detectedGame = GameFileScanner.selectGame(installedGames, rememberedPath);
        detectedGamePath = detectedGame != null ? detectedGame.getAbsolutePath() : null;
        launchGameButton.setEnabled(detectedGamePath != null);
        chooseGameButton.setVisibility(installedGames.size() > 1 ? View.VISIBLE : View.GONE);
        chooseGameButton.setEnabled(installedGames.size() > 1);
        frameLimitButton.setVisibility(detectedGame != null ? View.VISIBLE : View.GONE);
        frameLimitButton.setEnabled(detectedGame != null);
        shadingButton.setVisibility(detectedGame != null ? View.VISIBLE : View.GONE);
        shadingButton.setEnabled(detectedGame != null);

        if (detectedGamePath != null) {
            final String limit = getResources().getStringArray(R.array.launcher_frame_limits)
                    [videoIndex(GameVideoSetting.FRAME_LIMIT, detectedGamePath)];
            frameLimitButton.setText(getString(R.string.launcher_frame_limit, limit));
            final String shading = getResources().getStringArray(R.array.launcher_shading_modes)
                    [videoIndex(GameVideoSetting.SHADING, detectedGamePath)];
            shadingButton.setText(getString(R.string.launcher_shading, shading));
            updateStatusViews(getString(R.string.launcher_status_ready), detectedGamePath);
        } else {
            updateStatusViews(
                    getString(R.string.launcher_status_missing_game),
                    getString(R.string.launcher_game_path_hint, getPreferredImportDirectory()));
        }
    }

    private void updateStatusViews(final String statusText, final String gamePathText) {
        final StringBuilder status = new StringBuilder();
        if (isProbablyEmulator()) {
            status.append(getString(R.string.launcher_status_emulator_warning)).append('\n');
        }
        status.append(statusText);
        statusView.setText(status.toString().trim());
        gamePathView.setText(gamePathText);
    }

    private void ensureGameDirectories() {
        final File internalGamesDir = new File(getFilesDir(), "games");
        internalGamesDir.mkdirs();
        final File externalGamesDir = getExternalFilesDir("games");
        if (externalGamesDir != null) {
            externalGamesDir.mkdirs();
        }
    }

    private List<File> getCandidateRoots() {
        final List<File> roots = new ArrayList<>();
        roots.add(new File(getFilesDir(), "games"));
        roots.add(getFilesDir());
        final File externalFilesDir = getExternalFilesDir(null);
        if (externalFilesDir != null) {
            roots.add(externalFilesDir);
        }
        final File externalGamesDir = getExternalFilesDir("games");
        if (externalGamesDir != null) {
            roots.add(externalGamesDir);
        }
        return roots;
    }

    private String getPreferredImportDirectory() {
        final File externalGamesDir = getExternalFilesDir("games");
        if (externalGamesDir != null) {
            return externalGamesDir.getAbsolutePath();
        }
        return new File(getFilesDir(), "games").getAbsolutePath();
    }

    private static boolean isProbablyEmulator() {
        return Build.FINGERPRINT.startsWith("generic")
                || Build.FINGERPRINT.contains("emulator")
                || Build.FINGERPRINT.contains("/emu")
                || Build.MODEL.contains("Emulator")
                || Build.MODEL.contains("Android SDK built for x86")
                || Build.MODEL.startsWith("sdk_")
                || Build.BRAND.startsWith("generic")
                || Build.DEVICE.startsWith("generic")
                || Build.DEVICE.startsWith("emu")
                || Build.HARDWARE.equals("goldfish")
                || Build.HARDWARE.equals("ranchu")
                || Build.PRODUCT.startsWith("sdk_")
                || "google_sdk".equals(Build.PRODUCT);
    }
}
