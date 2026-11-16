package com.printguard.cam;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.SurfaceTexture;
import android.graphics.YuvImage;
import android.hardware.Camera;
import android.net.wifi.WifiInfo;
import android.net.wifi.WifiManager;
import android.os.Binder;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.provider.Settings;
import android.util.Base64;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.HttpURLConnection;
import java.net.NetworkInterface;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

@SuppressWarnings("deprecation")
public class CameraServerService extends Service implements Camera.PreviewCallback {
    private static final String TAG = "PrintGuardCam";
    private static final String CHANNEL_ID = "printguard_cam_channel";
    private static final int NOTIFICATION_ID = 1001;
    public static final int DEFAULT_PORT = 8080;

    public static final String PREFS_NAME = "printguard_cam_prefs";
    public static final String PREF_AUTH_ENABLED = "auth_enabled";
    public static final String PREF_AUTH_USER = "auth_user";
    public static final String PREF_AUTH_PASS = "auth_pass";
    public static final String PREF_OCTOPRINT_SYNC_ENABLED = "octoprint_sync_enabled";
    public static final String PREF_OCTOPRINT_URL = "octoprint_url";
    public static final String PREF_STREAMING_ENABLED = "streaming_enabled";
    public static final String PREF_HUB_ENABLED = "hub_enabled";
    public static final String PREF_HUB_URL = "hub_url";
    public static final String PREF_DEVICE_NAME = "device_name";
    public static final String DEFAULT_AUTH_USER = "admin";
    public static final String DEFAULT_AUTH_PASS = "R4st4Oct2601!";
    public static final String DEFAULT_OCTOPRINT_URL = "http://192.168.0.20";
    public static final String DEFAULT_HUB_URL = "https://printcam.deploynext.com";

    private final IBinder binder = new LocalBinder(this);
    private PowerManager.WakeLock wakeLock;
    private WifiManager.WifiLock wifiLock;
    private Camera camera;
    private SurfaceTexture offscreenTexture;
    private int currentCameraId = 0;
    private int targetWidth = 1280;
    private int targetHeight = 720;
    private int previewWidth = 1280;
    private int previewHeight = 720;
    private int rotationDegrees = 90;
    private boolean torchEnabled = false;
    private long lastEncodeTimeMs = 0;

    private ServerSocket serverSocket;
    private ExecutorService clientPool;
    private Thread pollerThread;
    private Thread hubHeartbeatThread;
    private Thread hubPushThread;
    private final Object hubNotifyLock = new Object();
    private final AtomicBoolean isRunning = new AtomicBoolean(false);
    private final AtomicReference<byte[]> latestJpeg = new AtomicReference<>(null);
    private final AtomicLong frameCounter = new AtomicLong(0);
    private final AtomicLong triggeredCaptures = new AtomicLong(0);
    private final AtomicInteger activeClients = new AtomicInteger(0);
    private volatile boolean authEnabled = true;
    private volatile String authUser = DEFAULT_AUTH_USER;
    private volatile String authPass = DEFAULT_AUTH_PASS;
    private volatile boolean octoprintSyncEnabled = false;
    private volatile String octoprintBaseUrl = DEFAULT_OCTOPRINT_URL;
    private volatile boolean streamingEnabled = true;
    private volatile boolean hubStreamingAllowed = true;
    private volatile boolean hubEnabled = true;
    private volatile String hubUrl = DEFAULT_HUB_URL;
    private volatile String deviceName = Build.MODEL;
    private volatile boolean hubDirectReachable = false;
    private volatile int hubViewers = 0;
    private volatile String hubStatusMessage = "Not connected";

    public static class LocalBinder extends Binder {
        private final CameraServerService service;

        public LocalBinder(CameraServerService service) {
            this.service = service;
        }

        public CameraServerService getService() {
            return service;
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        loadConfigFromPrefs();
        latestJpeg.set(createPlaceholderJpeg("Initializing camera..."));
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (!isRunning.get()) {
            loadConfigFromPrefs();
            startForegroundServiceInternal();
            startCameraCapture();
            startHttpServer(DEFAULT_PORT);
            startOctoPrintTriggerPoller();
            startHubClient();
        }
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return binder;
    }

    @Override
    public void onDestroy() {
        stopEverything();
        super.onDestroy();
    }

    public boolean isStreaming() {
        return isRunning.get();
    }

    public byte[] getLatestJpeg() {
        return latestJpeg.get();
    }

    public long getFrameCount() {
        return frameCounter.get();
    }

    public int getActiveClientCount() {
        return activeClients.get();
    }

    public boolean isTorchEnabled() {
        return torchEnabled;
    }

    public int getRotationDegrees() {
        return rotationDegrees;
    }

    public int getCurrentCameraId() {
        return currentCameraId;
    }

    public int getPreviewWidth() {
        return previewWidth;
    }

    public int getPreviewHeight() {
        return previewHeight;
    }

    public long getTriggeredCapturesCount() {
        return triggeredCaptures.get();
    }

    public boolean isAuthEnabled() {
        return authEnabled;
    }

    public String getAuthUser() {
        return authUser;
    }

    public boolean isOctoprintSyncEnabled() {
        return octoprintSyncEnabled;
    }

    public String getOctoprintBaseUrl() {
        return octoprintBaseUrl;
    }

    public boolean isStreamingEnabled() {
        return streamingEnabled;
    }

    public boolean isHubStreamingAllowed() {
        return hubStreamingAllowed;
    }

    public boolean isEffectiveStreaming() {
        return isRunning.get() && streamingEnabled && hubStreamingAllowed;
    }

    public boolean isHubEnabled() {
        return hubEnabled;
    }

    public String getHubUrl() {
        return hubUrl;
    }

    public String getDeviceName() {
        return deviceName;
    }

    public String getHubStatusMessage() {
        return hubStatusMessage;
    }

    /** Load persisted auth, streaming, hub, and OctoPrint settings into memory. */
    public void loadConfigFromPrefs() {
        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        authEnabled = prefs.getBoolean(PREF_AUTH_ENABLED, true);
        String u = prefs.getString(PREF_AUTH_USER, DEFAULT_AUTH_USER);
        String p = prefs.getString(PREF_AUTH_PASS, DEFAULT_AUTH_PASS);
        authUser = (u != null && !u.isEmpty()) ? u : DEFAULT_AUTH_USER;
        authPass = (p != null && !p.isEmpty()) ? p : DEFAULT_AUTH_PASS;
        octoprintSyncEnabled = prefs.getBoolean(PREF_OCTOPRINT_SYNC_ENABLED, false);
        String url = prefs.getString(PREF_OCTOPRINT_URL, DEFAULT_OCTOPRINT_URL);
        octoprintBaseUrl = (url != null && !url.trim().isEmpty())
                ? url.trim().replaceAll("/+$", "")
                : DEFAULT_OCTOPRINT_URL;
        streamingEnabled = prefs.getBoolean(PREF_STREAMING_ENABLED, true);
        hubEnabled = prefs.getBoolean(PREF_HUB_ENABLED, true);
        String hUrl = prefs.getString(PREF_HUB_URL, DEFAULT_HUB_URL);
        hubUrl = (hUrl != null && !hUrl.trim().isEmpty())
                ? hUrl.trim().replaceAll("/+$", "")
                : DEFAULT_HUB_URL;
        String dName = prefs.getString(PREF_DEVICE_NAME, Build.MODEL);
        deviceName = (dName != null && !dName.trim().isEmpty()) ? dName.trim() : Build.MODEL;
    }

    public void setStreamingEnabled(boolean enabled) {
        streamingEnabled = enabled;
        if (!enabled) {
            latestJpeg.set(createPlaceholderJpeg("Streaming disabled on phone"));
        }
        getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                .putBoolean(PREF_STREAMING_ENABLED, enabled)
                .apply();
        synchronized (hubNotifyLock) {
            hubNotifyLock.notifyAll();
        }
    }

    /** Persist and apply PrintCam Hub connection settings. */
    public void setHubConfig(boolean enabled, String url, String name) {
        String cleanUrl = (url != null && !url.trim().isEmpty())
                ? url.trim().replaceAll("/+$", "")
                : DEFAULT_HUB_URL;
        String cleanName = (name != null && !name.trim().isEmpty()) ? name.trim() : Build.MODEL;
        hubEnabled = enabled;
        hubUrl = cleanUrl;
        deviceName = cleanName;
        getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                .putBoolean(PREF_HUB_ENABLED, enabled)
                .putString(PREF_HUB_URL, cleanUrl)
                .putString(PREF_DEVICE_NAME, cleanName)
                .apply();
        if (enabled && isRunning.get()) {
            startHubClient();
        } else {
            stopHubClient();
            hubStatusMessage = "Hub sync disabled";
        }
    }

    /** Persist and apply HTTP Basic Auth settings. */
    public void updateAuthConfig(boolean enabled, String user, String pass) {
        String cleanUser = (user != null && !user.trim().isEmpty()) ? user.trim() : DEFAULT_AUTH_USER;
        String cleanPass = (pass != null && !pass.isEmpty()) ? pass : DEFAULT_AUTH_PASS;
        authEnabled = enabled;
        authUser = cleanUser;
        authPass = cleanPass;
        getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                .putBoolean(PREF_AUTH_ENABLED, enabled)
                .putString(PREF_AUTH_USER, cleanUser)
                .putString(PREF_AUTH_PASS, cleanPass)
                .apply();
    }

    /** Persist and apply OctoPrint polling/upload settings, starting or stopping the poller immediately. */
    public void setOctoprintConfig(boolean syncEnabled, String url) {
        String cleanUrl = (url != null && !url.trim().isEmpty())
                ? url.trim().replaceAll("/+$", "")
                : DEFAULT_OCTOPRINT_URL;
        octoprintSyncEnabled = syncEnabled;
        octoprintBaseUrl = cleanUrl;
        getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
                .putBoolean(PREF_OCTOPRINT_SYNC_ENABLED, syncEnabled)
                .putString(PREF_OCTOPRINT_URL, cleanUrl)
                .apply();
        if (syncEnabled && isRunning.get()) {
            startOctoPrintTriggerPoller();
        } else {
            stopOctoPrintTriggerPoller();
        }
    }

    public void setOctoprintBaseUrl(String url) {
        setOctoprintConfig(octoprintSyncEnabled, url);
    }

    public void startStreaming() {
        if (!isRunning.get()) {
            loadConfigFromPrefs();
            startForegroundServiceInternal();
            startCameraCapture();
            startHttpServer(DEFAULT_PORT);
            startOctoPrintTriggerPoller();
            startHubClient();
        }
    }

    public void stopEverything() {
        isRunning.set(false);
        stopHubClient();
        stopOctoPrintTriggerPoller();
        stopHttpServer();
        stopCameraCapture();
        if (wifiLock != null && wifiLock.isHeld()) {
            try {
                wifiLock.release();
            } catch (Exception ignored) {
            }
        }
        if (wakeLock != null && wakeLock.isHeld()) {
            try {
                wakeLock.release();
            } catch (Exception ignored) {
            }
        }
        stopForeground(true);
    }

    private void startForegroundServiceInternal() {
        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        if (pm != null && (wakeLock == null || !wakeLock.isHeld())) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "PrintGuardCam::StreamingWakeLock");
            wakeLock.acquire();
        }
        WifiManager wm = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
        if (wm != null && (wifiLock == null || !wifiLock.isHeld())) {
            wifiLock = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "PrintGuardCam::StreamingWifiLock");
            wifiLock.setReferenceCounted(false);
            wifiLock.acquire();
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            NotificationChannel channel = new NotificationChannel(
                    CHANNEL_ID,
                    "PrintGuard IP Camera Server",
                    NotificationManager.IMPORTANCE_LOW
            );
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm != null) {
                nm.createNotificationChannel(channel);
            }
        }

        Intent notificationIntent = new Intent(this, MainActivity.class);
        int pendingFlags = Build.VERSION.SDK_INT >= Build.VERSION_CODES.M
                ? PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT
                : PendingIntent.FLAG_UPDATE_CURRENT;
        PendingIntent pendingIntent = PendingIntent.getActivity(this, 0, notificationIntent, pendingFlags);

        String ip = getLocalIpAddress(this);
        Notification.Builder builder = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
                ? new Notification.Builder(this, CHANNEL_ID)
                : new Notification.Builder(this);

        Notification notification = builder
                .setContentTitle("PrintGuard IP Camera Active")
                .setContentText("http://" + ip + ":" + DEFAULT_PORT + "/?action=stream")
                .setSmallIcon(android.R.drawable.ic_menu_camera)
                .setContentIntent(pendingIntent)
                .setOngoing(true)
                .build();

        startForeground(NOTIFICATION_ID, notification);
    }

    public synchronized void startCameraCapture() {
        stopCameraCapture();
        try {
            int numCameras = Camera.getNumberOfCameras();
            if (numCameras <= 0) {
                latestJpeg.set(createPlaceholderJpeg("No camera hardware detected"));
                return;
            }
            if (currentCameraId >= numCameras) {
                currentCameraId = 0;
            }

            camera = Camera.open(currentCameraId);
            Camera.Parameters params = camera.getParameters();

            // Select targetWidth x targetHeight (default 1920x1080 Full HD) or closest supported size
            List<Camera.Size> sizes = params.getSupportedPreviewSizes();
            if (sizes != null && !sizes.isEmpty()) {
                Camera.Size chosen = sizes.get(0);
                int bestDiff = Integer.MAX_VALUE;
                for (Camera.Size s : sizes) {
                    int diff = Math.abs(s.width - targetWidth) + Math.abs(s.height - targetHeight);
                    if (diff < bestDiff) {
                        bestDiff = diff;
                        chosen = s;
                    }
                }
                previewWidth = chosen.width;
                previewHeight = chosen.height;
                params.setPreviewSize(previewWidth, previewHeight);
            }

            params.setPreviewFormat(ImageFormat.NV21);

            List<String> focusModes = params.getSupportedFocusModes();
            if (focusModes != null) {
                if (focusModes.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO)) {
                    params.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO);
                } else if (focusModes.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE)) {
                    params.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_PICTURE);
                } else if (focusModes.contains(Camera.Parameters.FOCUS_MODE_AUTO)) {
                    params.setFocusMode(Camera.Parameters.FOCUS_MODE_AUTO);
                }
            }

            List<String> flashModes = params.getSupportedFlashModes();
            if (flashModes != null) {
                if (torchEnabled && flashModes.contains(Camera.Parameters.FLASH_MODE_TORCH)) {
                    params.setFlashMode(Camera.Parameters.FLASH_MODE_TORCH);
                } else if (flashModes.contains(Camera.Parameters.FLASH_MODE_OFF)) {
                    params.setFlashMode(Camera.Parameters.FLASH_MODE_OFF);
                    torchEnabled = false;
                }
            }

            camera.setParameters(params);

            offscreenTexture = new SurfaceTexture(10);
            camera.setPreviewTexture(offscreenTexture);

            int bufSize = previewWidth * previewHeight * ImageFormat.getBitsPerPixel(ImageFormat.NV21) / 8;
            for (int i = 0; i < 3; i++) {
                camera.addCallbackBuffer(new byte[bufSize]);
            }
            camera.setPreviewCallbackWithBuffer(this);
            camera.startPreview();
            Log.i(TAG, "Camera started: " + previewWidth + "x" + previewHeight);
        } catch (Exception e) {
            Log.e(TAG, "Failed to start camera: " + e.getMessage(), e);
            latestJpeg.set(createPlaceholderJpeg("Camera Error: " + e.getMessage()));
        }
    }

    public synchronized void stopCameraCapture() {
        if (camera != null) {
            try {
                camera.setPreviewCallbackWithBuffer(null);
                camera.stopPreview();
            } catch (Exception ignored) {
            }
            try {
                camera.release();
            } catch (Exception ignored) {
            }
            camera = null;
        }
        if (offscreenTexture != null) {
            try {
                offscreenTexture.release();
            } catch (Exception ignored) {
            }
            offscreenTexture = null;
        }
    }

    public synchronized boolean setTorch(boolean enable) {
        if (camera == null) {
            torchEnabled = false;
            return false;
        }
        try {
            Camera.Parameters params = camera.getParameters();
            List<String> flashModes = params.getSupportedFlashModes();
            if (flashModes == null) {
                return false;
            }
            if (enable && flashModes.contains(Camera.Parameters.FLASH_MODE_TORCH)) {
                params.setFlashMode(Camera.Parameters.FLASH_MODE_TORCH);
                camera.setParameters(params);
                torchEnabled = true;
            } else {
                if (flashModes.contains(Camera.Parameters.FLASH_MODE_OFF)) {
                    params.setFlashMode(Camera.Parameters.FLASH_MODE_OFF);
                    camera.setParameters(params);
                }
                torchEnabled = false;
            }
            return torchEnabled;
        } catch (Exception e) {
            Log.e(TAG, "Torch error: " + e.getMessage());
            return torchEnabled;
        }
    }

    public synchronized boolean toggleTorch() {
        return setTorch(!torchEnabled);
    }

    public synchronized int switchCamera() {
        int count = Camera.getNumberOfCameras();
        if (count > 1) {
            currentCameraId = (currentCameraId + 1) % count;
            torchEnabled = false;
            startCameraCapture();
        }
        return currentCameraId;
    }

    public synchronized int cycleRotation() {
        rotationDegrees = (rotationDegrees + 90) % 360;
        return rotationDegrees;
    }

    public synchronized String cycleResolution() {
        if (targetWidth >= 1920) {
            targetWidth = 1280;
            targetHeight = 720;
        } else if (targetWidth >= 1280) {
            targetWidth = 640;
            targetHeight = 480;
        } else {
            targetWidth = 1920;
            targetHeight = 1080;
        }
        startCameraCapture();
        return previewWidth + "x" + previewHeight;
    }

    public byte[] captureFocusedPhoto() {
        try {
            synchronized (this) {
                if (camera != null) {
                    Camera.Parameters params = camera.getParameters();
                    List<String> focusModes = params.getSupportedFocusModes();
                    if (focusModes != null && focusModes.contains(Camera.Parameters.FOCUS_MODE_AUTO)) {
                        params.setFocusMode(Camera.Parameters.FOCUS_MODE_AUTO);
                        camera.setParameters(params);
                    }
                    final CountDownLatch latch = new CountDownLatch(1);
                    try {
                        camera.cancelAutoFocus();
                        camera.autoFocus((success, cam) -> latch.countDown());
                        latch.await(1200, TimeUnit.MILLISECONDS);
                    } catch (Exception ignored) {
                    }
                }
            }
            // Wait briefly after focus lock so the newly focused preview frame is encoded
            Thread.sleep(150);
            synchronized (this) {
                if (camera != null) {
                    try {
                        camera.cancelAutoFocus();
                        Camera.Parameters params = camera.getParameters();
                        List<String> focusModes = params.getSupportedFocusModes();
                        if (focusModes != null && focusModes.contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO)) {
                            params.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO);
                            camera.setParameters(params);
                        }
                    } catch (Exception ignored) {
                    }
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "AutoFocus capture warning: " + e.getMessage());
        }
        triggeredCaptures.incrementAndGet();
        byte[] jpeg = latestJpeg.get();
        return jpeg != null ? jpeg : createPlaceholderJpeg("Capturing...");
    }

    private synchronized void startOctoPrintTriggerPoller() {
        if (!isRunning.get() || !octoprintSyncEnabled) {
            return;
        }
        if (pollerThread != null && pollerThread.isAlive()) {
            return;
        }
        Thread thread = new Thread(() -> {
            while (isRunning.get() && octoprintSyncEnabled) {
                try {
                    String base = octoprintBaseUrl;
                    String phoneIp = getLocalIpAddress(CameraServerService.this);
                    URL pollUrl = new URL(base + "/plugin/printguard/phone_poll?ip=" + phoneIp + "&port=" + DEFAULT_PORT);
                    HttpURLConnection conn = (HttpURLConnection) pollUrl.openConnection();
                    conn.setConnectTimeout(2500);
                    conn.setReadTimeout(2500);
                    conn.setRequestMethod("GET");
                    int code = conn.getResponseCode();
                    if (code == 200) {
                        BufferedReader br = new BufferedReader(
                                new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8)
                        );
                        StringBuilder sb = new StringBuilder();
                        String line;
                        while ((line = br.readLine()) != null) {
                            sb.append(line);
                        }
                        br.close();
                        if (sb.toString().contains("\"capture_requested\":true")
                                || sb.toString().contains("\"capture_requested\": true")) {
                            byte[] focusedJpeg = captureFocusedPhoto();
                            uploadFocusedFrameToOctoPrint(base, focusedJpeg);
                        }
                    }
                    conn.disconnect();
                } catch (Exception ignored) {
                }
                try {
                    Thread.sleep(2500);
                } catch (InterruptedException ie) {
                    break;
                }
            }
        }, "PrintGuardTriggerPoll");
        thread.setDaemon(true);
        pollerThread = thread;
        thread.start();
    }

    private synchronized void stopOctoPrintTriggerPoller() {
        if (pollerThread != null) {
            pollerThread.interrupt();
            pollerThread = null;
        }
    }

    public String getCameraDeviceId() {
        String androidId = Settings.Secure.getString(getContentResolver(), Settings.Secure.ANDROID_ID);
        if (androidId == null || androidId.isEmpty()) {
            androidId = "device";
        }
        String suffix = androidId.length() > 6 ? androidId.substring(androidId.length() - 6) : androidId;
        String modelSlug = Build.MODEL.toLowerCase().replaceAll("[^a-z0-9]+", "-").replaceAll("^-|-$", "");
        if (modelSlug.isEmpty()) {
            modelSlug = "cam";
        }
        return modelSlug + "-" + suffix.toLowerCase();
    }

    private void applyBasicAuth(HttpURLConnection conn) {
        conn.setRequestProperty("User-Agent", "PrintGuardCam/1.1");
        String creds = authUser + ":" + authPass;
        String encoded = Base64.encodeToString(creds.getBytes(StandardCharsets.UTF_8), Base64.NO_WRAP);
        conn.setRequestProperty("Authorization", "Basic " + encoded);
    }

    private synchronized void startHubClient() {
        if (!isRunning.get() || !hubEnabled) {
            return;
        }
        if (hubHeartbeatThread == null || !hubHeartbeatThread.isAlive()) {
            Thread hb = new Thread(() -> {
                String devId = getCameraDeviceId();
                while (isRunning.get() && hubEnabled) {
                    try {
                        String base = hubUrl;
                        String phoneIp = getLocalIpAddress(CameraServerService.this);
                        JSONObject payload = new JSONObject();
                        payload.put("id", devId);
                        payload.put("name", deviceName);
                        payload.put("ip", phoneIp);
                        payload.put("port", DEFAULT_PORT);
                        payload.put("streaming_enabled", streamingEnabled);
                        payload.put("torch", torchEnabled);
                        payload.put("camera_id", currentCameraId);
                        payload.put("rotation", rotationDegrees);
                        payload.put("width", previewWidth);
                        payload.put("height", previewHeight);

                        URL url = new URL(base + "/api/devices/register");
                        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
                        conn.setConnectTimeout(4000);
                        conn.setReadTimeout(4000);
                        conn.setRequestMethod("POST");
                        conn.setRequestProperty("Content-Type", "application/json; charset=utf-8");
                        applyBasicAuth(conn);
                        conn.setDoOutput(true);
                        OutputStream os = conn.getOutputStream();
                        os.write(payload.toString().getBytes(StandardCharsets.UTF_8));
                        os.flush();
                        os.close();

                        int code = conn.getResponseCode();
                        if (code == 200) {
                            BufferedReader br = new BufferedReader(
                                    new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8)
                            );
                            StringBuilder sb = new StringBuilder();
                            String line;
                            while ((line = br.readLine()) != null) {
                                sb.append(line);
                            }
                            br.close();
                            JSONObject resp = new JSONObject(sb.toString());
                            hubDirectReachable = resp.optBoolean("direct_reachable", false);
                            hubStreamingAllowed = resp.optBoolean("streaming_allowed", true);
                            hubViewers = resp.optInt("viewers", 0);
                            hubStatusMessage = "Connected (" + (hubDirectReachable ? "LAN" : "Relay") + ")";
                            JSONArray cmds = resp.optJSONArray("commands");
                            if (cmds != null) {
                                for (int i = 0; i < cmds.length(); i++) {
                                    JSONObject cmd = cmds.optJSONObject(i);
                                    if (cmd != null) {
                                        executeHubAction(cmd.optString("action", ""));
                                    }
                                }
                            }
                        } else {
                            hubStatusMessage = "Hub HTTP " + code;
                        }
                        conn.disconnect();
                    } catch (Exception e) {
                        hubStatusMessage = "Hub offline: " + e.getMessage();
                    }
                    synchronized (hubNotifyLock) {
                        try {
                            hubNotifyLock.wait(2500);
                        } catch (InterruptedException ie) {
                            break;
                        }
                    }
                }
            }, "PrintCamHubHeartbeat");
            hb.setDaemon(true);
            hubHeartbeatThread = hb;
            hb.start();
        }

        if (hubPushThread == null || !hubPushThread.isAlive()) {
            Thread push = new Thread(() -> {
                String devId = getCameraDeviceId();
                long lastSentFrame = -1;
                while (isRunning.get() && hubEnabled) {
                    try {
                        if (!hubDirectReachable && isEffectiveStreaming() && hubViewers > 0) {
                            long count = frameCounter.get();
                            byte[] jpeg = latestJpeg.get();
                            if (jpeg != null && jpeg.length > 0 && count != lastSentFrame) {
                                lastSentFrame = count;
                                URL url = new URL(hubUrl + "/api/devices/" + devId + "/frame");
                                HttpURLConnection conn = (HttpURLConnection) url.openConnection();
                                conn.setConnectTimeout(3000);
                                conn.setReadTimeout(3000);
                                conn.setRequestMethod("POST");
                                conn.setRequestProperty("Content-Type", "image/jpeg");
                                applyBasicAuth(conn);
                                conn.setDoOutput(true);
                                OutputStream os = conn.getOutputStream();
                                os.write(jpeg);
                                os.flush();
                                os.close();
                                conn.getResponseCode();
                                conn.disconnect();
                            }
                            Thread.sleep(125);
                        } else {
                            Thread.sleep(300);
                        }
                    } catch (InterruptedException ie) {
                        break;
                    } catch (Exception ignored) {
                        try {
                            Thread.sleep(500);
                        } catch (InterruptedException ie2) {
                            break;
                        }
                    }
                }
            }, "PrintCamHubFramePush");
            push.setDaemon(true);
            hubPushThread = push;
            push.start();
        }
    }

    private synchronized void stopHubClient() {
        if (hubHeartbeatThread != null) {
            hubHeartbeatThread.interrupt();
            hubHeartbeatThread = null;
        }
        if (hubPushThread != null) {
            hubPushThread.interrupt();
            hubPushThread = null;
        }
        notifyHubDisconnect();
    }

    private void notifyHubDisconnect() {
        final String base = hubUrl;
        final String devId = getCameraDeviceId();
        Thread t = new Thread(() -> {
            try {
                URL url = new URL(base + "/api/devices/" + devId + "/disconnect");
                HttpURLConnection conn = (HttpURLConnection) url.openConnection();
                conn.setConnectTimeout(3000);
                conn.setReadTimeout(3000);
                conn.setRequestMethod("POST");
                applyBasicAuth(conn);
                conn.setDoOutput(true);
                conn.getOutputStream().close();
                conn.getResponseCode();
                conn.disconnect();
            } catch (Exception ignored) {
            }
        }, "PrintCamHubDisconnect");
        t.setDaemon(true);
        t.start();
    }

    private void executeHubAction(String action) {
        if ("torch".equals(action)) {
            toggleTorch();
        } else if ("switch_camera".equals(action)) {
            switchCamera();
        } else if ("rotate".equals(action)) {
            cycleRotation();
        } else if ("resolution".equals(action)) {
            cycleResolution();
        }
    }

    private void uploadFocusedFrameToOctoPrint(String base, byte[] jpegBytes) {
        if (jpegBytes == null || jpegBytes.length == 0) return;
        try {
            URL uploadUrl = new URL(base + "/plugin/printguard/upload_phone_frame");
            HttpURLConnection up = (HttpURLConnection) uploadUrl.openConnection();
            up.setConnectTimeout(4000);
            up.setReadTimeout(4000);
            up.setRequestMethod("POST");
            up.setRequestProperty("Content-Type", "image/jpeg");
            up.setDoOutput(true);
            OutputStream os = up.getOutputStream();
            os.write(jpegBytes);
            os.flush();
            os.close();
            up.getResponseCode();
            up.disconnect();
        } catch (Exception e) {
            Log.w(TAG, "Failed to push focused frame: " + e.getMessage());
        }
    }

    @Override
    public void onPreviewFrame(byte[] data, Camera cam) {
        if (data == null || cam == null) {
            return;
        }
        try {
            if (!streamingEnabled || !hubStreamingAllowed) {
                return;
            }
            long now = System.currentTimeMillis();
            // Throttle JPEG encoding to ~10 FPS for crisp 720p/1080p without Wi-Fi saturation
            if (now - lastEncodeTimeMs >= 100) {
                lastEncodeTimeMs = now;
                YuvImage yuv = new YuvImage(data, ImageFormat.NV21, previewWidth, previewHeight, null);
                ByteArrayOutputStream rawOut = new ByteArrayOutputStream();
                int firstPassQuality = (rotationDegrees != 0) ? 92 : 85;
                yuv.compressToJpeg(new Rect(0, 0, previewWidth, previewHeight), firstPassQuality, rawOut);
                byte[] jpegBytes = rawOut.toByteArray();

                if (rotationDegrees != 0) {
                    Bitmap bmp = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.length);
                    if (bmp != null) {
                        Matrix matrix = new Matrix();
                        matrix.postRotate(rotationDegrees);
                        Bitmap rotated = Bitmap.createBitmap(
                                bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), matrix, true
                        );
                        ByteArrayOutputStream rotOut = new ByteArrayOutputStream();
                        rotated.compress(Bitmap.CompressFormat.JPEG, 85, rotOut);
                        jpegBytes = rotOut.toByteArray();
                        bmp.recycle();
                        rotated.recycle();
                    }
                }

                latestJpeg.set(jpegBytes);
                frameCounter.incrementAndGet();
            }
        } catch (Exception e) {
            Log.w(TAG, "Frame encode error: " + e.getMessage());
        } finally {
            try {
                cam.addCallbackBuffer(data);
            } catch (Exception ignored) {
            }
        }
    }

    private void startHttpServer(final int port) {
        isRunning.set(true);
        clientPool = Executors.newCachedThreadPool();
        Thread acceptThread = new Thread(() -> {
            try {
                serverSocket = new ServerSocket(port);
                Log.i(TAG, "HTTP server listening on port " + port);
                while (isRunning.get() && !serverSocket.isClosed()) {
                    final Socket client = serverSocket.accept();
                    clientPool.submit(() -> handleClient(client));
                }
            } catch (Exception e) {
                if (isRunning.get()) {
                    Log.e(TAG, "HTTP accept error: " + e.getMessage());
                }
            }
        }, "PrintGuardHttpAccept");
        acceptThread.setDaemon(true);
        acceptThread.start();
    }

    private void stopHttpServer() {
        if (serverSocket != null) {
            try {
                serverSocket.close();
            } catch (Exception ignored) {
            }
            serverSocket = null;
        }
        if (clientPool != null) {
            clientPool.shutdownNow();
            clientPool = null;
        }
    }

    private void handleClient(Socket socket) {
        activeClients.incrementAndGet();
        try {
            socket.setSoTimeout(5000);
            socket.setTcpNoDelay(true);
            socket.setSoLinger(true, 2);
            BufferedReader reader = new BufferedReader(
                    new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8)
            );
            String requestLine = reader.readLine();
            if (requestLine == null || requestLine.isEmpty()) {
                return;
            }
            // Read headers and extract Authorization if present
            String authHeader = null;
            String line;
            while ((line = reader.readLine()) != null && !line.isEmpty()) {
                if (line.regionMatches(true, 0, "Authorization:", 0, 14)) {
                    authHeader = line.substring(14).trim();
                }
            }

            OutputStream out = socket.getOutputStream();
            if (!isAuthorized(authHeader)) {
                writeUnauthorizedResponse(out);
                return;
            }

            String[] parts = requestLine.split(" ");
            String fullPath = parts.length > 1 ? parts[1] : "/";

            if (fullPath.startsWith("/capture") || fullPath.contains("action=capture")) {
                if (!isEffectiveStreaming()) {
                    writeErrorResponse(out, 503, "Service Unavailable", "Streaming is disabled");
                    return;
                }
                writeJpegResponse(out, captureFocusedPhoto());

            } else if (fullPath.contains("action=snapshot")
                    || fullPath.startsWith("/shot.jpg")
                    || fullPath.startsWith("/snapshot")) {
                if (!isEffectiveStreaming()) {
                    writeErrorResponse(out, 503, "Service Unavailable", "Streaming is disabled");
                    return;
                }
                byte[] jpeg = latestJpeg.get();
                if (jpeg == null) {
                    jpeg = createPlaceholderJpeg("Waiting for frame...");
                }
                writeJpegResponse(out, jpeg);

            } else if (fullPath.contains("action=stream")
                    || fullPath.startsWith("/video")
                    || fullPath.startsWith("/stream")) {
                if (!isEffectiveStreaming()) {
                    writeErrorResponse(out, 503, "Service Unavailable", "Streaming is disabled");
                    return;
                }
                socket.setSoTimeout(0);
                String boundary = "boundarydonotcross";
                String headers = "HTTP/1.1 200 OK\r\n"
                        + "Content-Type: multipart/x-mixed-replace;boundary=" + boundary + "\r\n"
                        + "Access-Control-Allow-Origin: *\r\n"
                        + "Cache-Control: no-store, no-cache, must-revalidate, max-age=0\r\n"
                        + "Connection: close\r\n\r\n";
                out.write(headers.getBytes(StandardCharsets.UTF_8));
                out.flush();

                while (isRunning.get() && streamingEnabled && hubStreamingAllowed && !socket.isClosed()) {
                    byte[] jpeg = latestJpeg.get();
                    if (jpeg != null) {
                        String frameHeader = "--" + boundary + "\r\n"
                                + "Content-Type: image/jpeg\r\n"
                                + "Content-Length: " + jpeg.length + "\r\n\r\n";
                        out.write(frameHeader.getBytes(StandardCharsets.UTF_8));
                        out.write(jpeg);
                        out.write("\r\n".getBytes(StandardCharsets.UTF_8));
                        out.flush();
                    }
                    Thread.sleep(90);
                }

            } else if (fullPath.startsWith("/torch")) {
                boolean newState;
                if (fullPath.contains("state=on")) {
                    newState = setTorch(true);
                } else if (fullPath.contains("state=off")) {
                    newState = setTorch(false);
                } else {
                    newState = toggleTorch();
                }
                String json = "{\"ok\":true,\"torch\":" + newState + "}";
                writeJsonResponse(out, json);

            } else if (fullPath.startsWith("/switch_camera")) {
                int camId = switchCamera();
                String json = "{\"ok\":true,\"camera_id\":" + camId + "}";
                writeJsonResponse(out, json);

            } else if (fullPath.startsWith("/rotate")) {
                int rot = cycleRotation();
                String json = "{\"ok\":true,\"rotation\":" + rot + "}";
                writeJsonResponse(out, json);

            } else if (fullPath.startsWith("/resolution")) {
                String res = cycleResolution();
                String json = "{\"ok\":true,\"resolution\":\"" + res + "\",\"width\":" + previewWidth + ",\"height\":" + previewHeight + "}";
                writeJsonResponse(out, json);

            } else if (fullPath.startsWith("/status")) {
                String json = "{\"ok\":true,\"streaming\":" + isEffectiveStreaming()
                        + ",\"streaming_enabled\":" + streamingEnabled
                        + ",\"hub_streaming_allowed\":" + hubStreamingAllowed
                        + ",\"torch\":" + torchEnabled
                        + ",\"camera_id\":" + currentCameraId
                        + ",\"rotation\":" + rotationDegrees
                        + ",\"width\":" + previewWidth
                        + ",\"height\":" + previewHeight
                        + ",\"frames\":" + frameCounter.get()
                        + ",\"clients\":" + activeClients.get() + "}";
                writeJsonResponse(out, json);

            } else {
                String ip = getLocalIpAddress(this);
                String html = "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                        + "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                        + "<title>PrintGuard IP Camera</title>"
                        + "<style>body{background:#12151c;color:#e8eef7;font-family:sans-serif;text-align:center;padding:16px;}"
                        + ".card{max-width:680px;margin:0 auto;background:#1c212c;padding:16px;border-radius:10px;}"
                        + "img{max-width:100%;border-radius:6px;border:2px solid #2e384d;}"
                        + "button{background:#2b6cb0;color:#fff;border:none;padding:10px 16px;margin:6px;border-radius:6px;cursor:pointer;font-size:14px;}"
                        + "code{background:#111318;padding:3px 6px;border-radius:4px;color:#7ec8e3;}</style></head>"
                        + "<body><div class='card'><h2>PrintGuard Android IP Camera</h2>"
                        + "<p>Stream: <code>http://" + ip + ":" + DEFAULT_PORT + "/?action=stream</code><br>"
                        + "Snapshot: <code>http://" + ip + ":" + DEFAULT_PORT + "/?action=snapshot</code></p>"
                        + "<div><img src='/?action=stream' /></div>"
                        + "<div style='margin-top:12px;'>"
                        + "<button onclick=\"fetch('/torch?state=toggle',{credentials:'same-origin'})\">Toggle Flashlight</button>"
                        + "<button onclick=\"fetch('/switch_camera',{credentials:'same-origin'})\">Switch Camera</button>"
                        + "<button onclick=\"fetch('/rotate',{credentials:'same-origin'})\">Rotate 90°</button>"
                        + "</div></div></body></html>";
                byte[] body = html.getBytes(StandardCharsets.UTF_8);
                String headers = "HTTP/1.1 200 OK\r\n"
                        + "Content-Type: text/html; charset=utf-8\r\n"
                        + "Content-Length: " + body.length + "\r\n"
                        + "Connection: close\r\n\r\n";
                out.write(headers.getBytes(StandardCharsets.UTF_8));
                out.write(body);
                out.flush();
            }
        } catch (Exception ignored) {
        } finally {
            activeClients.decrementAndGet();
            try {
                socket.close();
            } catch (Exception ignored) {
            }
        }
    }

    private boolean isAuthorized(String authHeader) {
        if (!authEnabled) {
            return true;
        }
        if (authHeader == null || !authHeader.regionMatches(true, 0, "Basic ", 0, 6)) {
            return false;
        }
        try {
            String token = authHeader.substring(6).trim();
            byte[] decodedBytes = Base64.decode(token, Base64.DEFAULT);
            String decoded = new String(decodedBytes, StandardCharsets.UTF_8);
            int colon = decoded.indexOf(':');
            if (colon < 0) {
                return false;
            }
            String user = decoded.substring(0, colon);
            String pass = decoded.substring(colon + 1);
            boolean userMatch = MessageDigest.isEqual(
                    user.getBytes(StandardCharsets.UTF_8),
                    authUser.getBytes(StandardCharsets.UTF_8)
            );
            boolean passMatch = MessageDigest.isEqual(
                    pass.getBytes(StandardCharsets.UTF_8),
                    authPass.getBytes(StandardCharsets.UTF_8)
            );
            return userMatch && passMatch;
        } catch (IllegalArgumentException e) {
            return false;
        }
    }

    private void writeErrorResponse(OutputStream out, int code, String reason, String message) throws Exception {
        byte[] body = message.getBytes(StandardCharsets.UTF_8);
        String headers = "HTTP/1.1 " + code + " " + reason + "\r\n"
                + "Content-Type: text/plain; charset=utf-8\r\n"
                + "Content-Length: " + body.length + "\r\n"
                + "Cache-Control: no-store\r\n"
                + "Connection: close\r\n\r\n";
        out.write(headers.getBytes(StandardCharsets.UTF_8));
        out.write(body);
        out.flush();
    }

    private void writeUnauthorizedResponse(OutputStream out) throws Exception {
        byte[] body = "401 Unauthorized".getBytes(StandardCharsets.UTF_8);
        String headers = "HTTP/1.1 401 Unauthorized\r\n"
                + "WWW-Authenticate: Basic realm=\"PrintGuard IP Cam\"\r\n"
                + "Content-Type: text/plain; charset=utf-8\r\n"
                + "Content-Length: " + body.length + "\r\n"
                + "Cache-Control: no-store, no-cache, must-revalidate, max-age=0\r\n"
                + "Connection: close\r\n\r\n";
        out.write(headers.getBytes(StandardCharsets.UTF_8));
        out.write(body);
        out.flush();
    }

    private void writeJpegResponse(OutputStream out, byte[] jpeg) throws Exception {
        String headers = "HTTP/1.1 200 OK\r\n"
                + "Content-Type: image/jpeg\r\n"
                + "Content-Length: " + jpeg.length + "\r\n"
                + "Access-Control-Allow-Origin: *\r\n"
                + "Cache-Control: no-store, no-cache, must-revalidate, max-age=0\r\n"
                + "Connection: close\r\n\r\n";
        out.write(headers.getBytes(StandardCharsets.UTF_8));
        out.write(jpeg);
        out.flush();
    }

    private void writeJsonResponse(OutputStream out, String json) throws Exception {
        byte[] body = json.getBytes(StandardCharsets.UTF_8);
        String headers = "HTTP/1.1 200 OK\r\n"
                + "Content-Type: application/json\r\n"
                + "Access-Control-Allow-Origin: *\r\n"
                + "Content-Length: " + body.length + "\r\n"
                + "Connection: close\r\n\r\n";
        out.write(headers.getBytes(StandardCharsets.UTF_8));
        out.write(body);
        out.flush();
    }

    public static byte[] createPlaceholderJpeg(String text) {
        Bitmap bmp = Bitmap.createBitmap(640, 480, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(bmp);
        canvas.drawColor(Color.rgb(24, 28, 36));
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        paint.setColor(Color.rgb(210, 225, 245));
        paint.setTextSize(24f);
        canvas.drawText("PrintGuard Android IP Cam", 160, 215, paint);
        paint.setTextSize(18f);
        canvas.drawText(text, 160, 255, paint);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        bmp.compress(Bitmap.CompressFormat.JPEG, 80, out);
        bmp.recycle();
        return out.toByteArray();
    }

    public static String getLocalIpAddress(Context context) {
        try {
            if (context != null) {
                WifiManager wm = (WifiManager) context.getApplicationContext().getSystemService(Context.WIFI_SERVICE);
                if (wm != null) {
                    WifiInfo info = wm.getConnectionInfo();
                    int ipInt = info != null ? info.getIpAddress() : 0;
                    if (ipInt != 0) {
                        return String.format(
                                "%d.%d.%d.%d",
                                (ipInt & 0xff),
                                (ipInt >> 8 & 0xff),
                                (ipInt >> 16 & 0xff),
                                (ipInt >> 24 & 0xff)
                        );
                    }
                }
            }
            List<NetworkInterface> interfaces = Collections.list(NetworkInterface.getNetworkInterfaces());
            for (NetworkInterface intf : interfaces) {
                for (InetAddress addr : Collections.list(intf.getInetAddresses())) {
                    if (!addr.isLoopbackAddress() && addr instanceof Inet4Address) {
                        return addr.getHostAddress();
                    }
                }
            }
        } catch (Exception ignored) {
        }
        return "127.0.0.1";
    }
}
