# Phase 3 device test checklist

## Build and install

From the project root in PowerShell:

```powershell
cd mobile_app
flutter build apk --profile --split-per-abi
$adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
& $adb devices -l
$abi = (& $adb shell getprop ro.product.cpu.abi).Trim()
$apkName = switch ($abi) {
  'arm64-v8a' { 'app-arm64-v8a-profile.apk' }
  'armeabi-v7a' { 'app-armeabi-v7a-profile.apk' }
  'x86_64' { 'app-x86_64-profile.apk' }
  default { throw "No split APK for device ABI: $abi" }
}
& $adb install -r "build\app\outputs\flutter-apk\$apkName"
```

If Android SDK is installed elsewhere, set `$adb` to that SDK's
`platform-tools\adb.exe`. Install the debug APK on a physical phone or emulator.

## Android/Python parity

1. Open the profile app and tap the developer-mode icon in the home app
   bar to open **Device diagnostics**. The icon is hidden in release builds.
2. Tap **Run Android parity check**. The debug-only runner preprocesses five
   saved CEDAR signatures with the app's Kotlin/OpenCV pipeline, runs the
   shipped TFLite model, and compares each 128D embedding with the saved Python
   output.
3. Record the overall maximum absolute difference and each sample's cosine
   similarity. Use **Copy result** to save the report.

The raw samples and expected Python embeddings are only included in the Android
debug/profile assets under `mobile_app/android/app/src/{debug,profile}/assets/phase3_parity/`.
They are not bundled in release builds.

## Offline and scenario checks

Turn on airplane mode, force-stop the app, reopen it, then confirm each works
without a network connection:

- Capture or import three genuine signatures, enroll, then verify a fourth.
- A different genuine signature is accepted; record its displayed similarity
  and decision.
- Try a skilled forgery and a signature from another writer; record each
  decision.
- Try a small rotation or a lighting change and record the result.
- Enroll with one reference from another writer; confirm the consistency
  warning identifies the outlier image and offers **Re-capture** and
  **Continue anyway**.
- Select the same image three times; confirm the duplicate-reference warning.
- Try a blurry image and an empty sheet; record the rejection message.
- Try to verify with fewer than three references; confirm verification is
  unavailable.
- Rotate the screen during capture, enrollment, and verification; confirm the
  app returns to the same step without losing the references.

## Timing and memory

1. In **Device diagnostics**, tap **Run 50-run device benchmark** and select a
   clear signature photo. The first inference is a warm-up; the displayed
   averages cover the following 50 runs and include decode, preprocessing, and
   encoding in total time.
2. Start log capture before relaunching the app to measure startup and collect
   process memory:

```powershell
& $adb logcat -c
& $adb shell am force-stop com.example.signature.signature_verification
& $adb shell monkey -p com.example.signature.signature_verification 1
& $adb logcat -d -s SignaturePerf:I
```

The `first_flutter_frame_ms` value measures Android activity creation through
the first Flutter frame. The benchmark screen reports average preprocessing,
encoding, total time, PSS, and private-dirty memory. Log entries use the
`SignaturePerf` tag.

Record the APK and model sizes on the build computer:

```powershell
Get-ChildItem mobile_app\build\app\outputs\flutter-apk\*-profile.apk |
  Select-Object Name,Length
Get-Item mobile_app\assets\models\signature_encoder.tflite |
  Select-Object Name,Length
```

Repeat on a low-end phone if available. Attach the copied parity report, the
`SignaturePerf` output, device model/Android version, and scenario outcomes to
the Phase 3 results.

## Results to fill in

| Measurement | Result |
|---|---|
| Device model / Android version | |
| Parity max absolute difference | |
| Parity minimum cosine similarity | |
| Startup to first Flutter frame | |
| Average preprocessing time (50 runs) | |
| Average encoding time (50 runs) | |
| Average total time (50 runs) | |
| Process PSS / private-dirty memory | |
| APK size / model size | |
| Airplane mode and scenario checks | |
