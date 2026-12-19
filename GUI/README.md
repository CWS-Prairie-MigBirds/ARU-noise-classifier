# ARU Noise Classifier 0.3.1

Point-and-click screening of ARU recordings for noise. The app measures each WAV or FLAC recording
exactly as `03_covariate_prep.R` does (Ruido 1.1.1 behaviour; FLAC is decoded losslessly to the same
samples as the WAV it was made from, so the measurements are identical), runs the two fitted models (ordinal model and
BRT), flags recordings the models disagree on, lets you label a random sample as Good or Bad by
listening and looking at colour spectrograms, and helps you choose the BRT threshold.

Everything runs on your own computer and opens in your web browser (Edge, Chrome, Firefox or
Safari). Nothing is uploaded, and no internet connection is needed after installing.

## Install

### Windows 10 or 11
1. Download **ARU-Noise-Classifier-0.3.1-Windows-Setup.exe** and double-click it.
2. If Windows shows *"Windows protected your PC"*, click **More info → Run anyway**. This appears
   because the installer is not yet signed with a code-signing certificate.
3. Click **Next → Install → Finish**. No administrator rights are needed.

Start it from the **Start menu** or the **desktop icon**. To remove it: *Settings → Apps → ARU Noise
Classifier → Uninstall*. Your recordings and results are never touched by installing or removing.

### macOS 11 (Big Sur) or later, Apple Silicon or Intel
1. Download **ARU-Noise-Classifier-0.3.1-macOS.zip** and double-click it to unzip.
2. Drag **ARU Noise Classifier** into your **Applications** folder.
3. Double-click it. The first time, macOS says it *"could not verify"* the app (it is not yet signed
   by an Apple developer account). Click **Done**, open **System Settings → Privacy & Security**,
   scroll down and click **Open Anyway** next to ARU Noise Classifier, then confirm.
   On macOS 14 and earlier you can instead right-click the app and choose **Open**.

The app has no window of its own: it opens a page in your browser. Opening the app again while it
runs simply reopens the page. To remove it, drag it to the Bin.

### Fedora / Linux
```
python3 ~/Downloads/aru_noise_gui.py
```
The first start sets up a private Python environment (about 1–2 minutes, internet needed once) and
adds **ARU Noise Classifier** to the app menu. After that, start it from the menu.

## Using it

1. **Classify recordings**: choose the folder with your recordings and where to save the results.
2. **Results**: recordings both models call Good are your clean set; disagreements are flagged.
3. **Validate**: pick a group (e.g. *Models disagree* or *Both models say Bad*), listen and label
   each recording Good or Bad, then press **Done** to update the results file.
4. **Threshold**: see how the BRT threshold performs on all recordings and on your labels, and
   **Re-classify** with a new one (a new results file is written; the old one is kept).

Press **Quit** (top right) when you are finished. If you just close the tab, the app stops by itself
after 20 minutes without activity (never during a run).

## What it never does
- Change, move or delete your recordings: they are only read, and their size and modification time
  are checked after every run.
- Write outside the results folder it creates (apart from its own settings and picture cache).
- Overwrite a results file when the threshold changes. Validation labels update the current results
  file and are also appended to `validation_log.csv`.
- Send anything over the network: the page is served only to this computer.

App settings, cache and log: `%LOCALAPPDATA%\aru-noise-gui` (Windows),
`~/Library/Application Support/aru-noise-gui` (macOS), `~/.local/share/aru-noise-gui` (Linux).
