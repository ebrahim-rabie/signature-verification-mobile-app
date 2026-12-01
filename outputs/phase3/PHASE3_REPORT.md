# Phase 3: parity and device diagnostics

## Changes

- `mobile_app/android/app/src/main/kotlin/.../MainActivity.kt` now times image
  preprocessing and TFLite encoding, logs first Flutter frame startup and
  process memory under the `SignaturePerf` tag, and provides debug parity and
  50-run benchmark methods.
- The diagnostics screen is available from a developer-mode icon in debug and
  profile builds. It can run the five saved parity samples and a warmed 50-run
  benchmark, then copy the results. The icon is hidden in release builds.
- Five raw parity images and their saved Python embeddings are included only
  under the Android debug/profile asset source sets. Debug and profile APKs
  contain the test assets; release builds exclude them.
- Dart tests now cover preprocessing input rejection, accepting a decision at
  the exact threshold, and opening the diagnostics screen. Existing tests cover
  distance calculations, reference outlier detection, and resetting session
  state.
- `DEVICE_TEST_CHECKLIST.md` gives install, offline, scenario, parity, and
  timing steps.

## Local verification

| Check | Result |
|---|---|
| Flutter analysis | No issues found |
| Flutter tests | 16 passed |
| Debug build | Passed for arm64-v8a, armeabi-v7a, and x86_64 |
| Profile build | Passed for arm64-v8a, armeabi-v7a, and x86_64 |
| Parity test inputs in APK | Six test assets found in each debug/profile APK (five images and expected outputs) |
| Release manifest INTERNET permission | None in `src/main/AndroidManifest.xml`; the debug manifest adds it for Flutter development tooling |

The split profile APK sizes are 67,568,652 bytes (arm64-v8a), 55,362,250 bytes
(armeabi-v7a), and 106,316,785 bytes (x86_64). The TFLite model is 2,095,060
bytes. A 287 MB universal debug APK was not used for the phone install.

## Device results and limits

The Realme RMX2020 (Android 10, arm64-v8a) was detected and the 64.4 MB profile
APK installed successfully without uninstalling the existing app. A startup
log before the screen redesign measured first Flutter frame at **642.8 ms**,
PSS at **94,906 KB**, and private-dirty memory at **59,020 KB**. These are
pre-redesign startup measurements only.

The phone disconnected before the parity action completed. The Android/Python
embedding maximum difference, post-redesign startup, 50-run timings, airplane
mode behavior, and capture/rotation scenarios remain unmeasured. No device
numbers are inferred from desktop results.

The app has a debug/profile parity runner ready to produce the maximum absolute
embedding difference on a phone or emulator. See `DEVICE_TEST_CHECKLIST.md`,
run the parity and scenario steps, and return the copied output and device
model/Android version to complete this phase.

## Phase 3 requirements status

- **Parity — partly done:** runner and saved Python references are ready;
  actual Android difference awaits a phone/emulator run.
- **Automated tests — partly done:** Dart tests cover input guards, math,
  threshold decisions, consistency/outlier logic, and reset. Native
  preprocessing is exercised by the Android parity runner, which has not yet
  been run on a device.
- **Device checklist and timing logs — partly done:** benchmark, startup/memory
  logs, and checklist are ready; device measurements are missing.
- **Device scenario tests — cannot verify here:** use the checklist and report
  the results.
- **Offline manifest — partly verified:** the main/release manifest has no
  INTERNET permission. The debug build includes the standard Flutter tooling
  permission; verify offline behavior using the debug app in airplane mode.
