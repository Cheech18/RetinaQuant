# RetinaQuant V1.1 — GitHub / Streamlit edition
Local, rule-based zebrafish retinal microscopy analysis. This release adds direct local large-file reading, image series and Z/time selection. It retains V1's GCL segmentation, classification and review rules. No trained ML model.

## Install / upgrade (Windows)
1. Close the previous Streamlit server with Ctrl+C in its terminal.
2. Extract the entire new ZIP. Keep the V1 folder as a backup.
3. In the new RetinaQuant_v11 folder, use Ctrl+L in File Explorer, type powershell, then Enter.
4. Run the commands below individually. Python 3.12 is recommended; dependencies install only once.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:RETINAQUANT_ENABLE_LOCAL_FILES="1"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

The app opens at the local address shown in the terminal, normally http://localhost:8501.
On later starts, only run the last two commands. Do not turn off Smart App Control or other OS protections to run the optional batch launcher.

## macOS/Linux
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
RETINAQUANT_ENABLE_LOCAL_FILES=1 .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

## Open a 5 GB+ local LIF or TIFF
- Choose **Open large local LIF / TIFF** in Image source. If this option is absent, start the trusted local instance with the environment variable above and run from this project folder (explicit loopback command-line option).
- Locate the LIF/TIFF file on the same computer that runs the app. On Windows right-click it and choose **Copy as path** (or Shift+right-click). Paste the full path into the app, including the filename extension. Surrounding quotes are accepted.
- The app reads the metadata and lists available image series, axis sizes and bit depth. Choose a series with at least three identifiable channels. A single-channel series cannot be analyzed as a 3-channel image.
- Select Z-slice, time point and any other non-spatial dimension shown. These controls are one-based; exports record zero-based indices. Confirm how your lab defines slice numbers: if "level 7" is one-based, choose 7; if zero-based, choose 8.
- Assign the source channels for nuclear, EdU and Rbpms signals. Default indices 0,1,2 are the order from the original 9dpl sample, not a guarantee for other data.
- Click **Load selected image plane**. Only three raw selected frames are read, not the whole container or Z-stack. No projection is applied. For LIF the liffile library reads individual grayscale frame offsets. For TIFF the app uses memory mapping when possible, or decodes selected axis-aligned TIFF pages. Some uncommon layouts need Fiji re-export.
- Check the image and edit the GCL centerline. A preset exists for the original 1437×540 sample, but must be visually verified; do not reuse it blindly on a different section.
- Confirm the GCL band, then click **Run cell analysis**.
- Inspect results, review individual cells, and export a ZIP with CSVs, plots and analysis settings. Settings now include file name, series name/index, axis sizes, selected zero-based plane and channel indices. Results are session-only until downloaded.

## File sizes and safety
- No whole-container size cap in local mode. A 5.35 GB synthetic LIF and 5.35 GB synthetic BigTIFF were each opened and a single 3×1024×1024 uint16 plane was checked for exact sample values. These test files were sparse synthetic containers; no laboratory file was used.
- Decoded analysis limits remain 20 million pixels and 160 MB per selected channel; actual RAM use is higher than raw plane size because image processing uses work arrays. Large individual planes can still exhaust RAM. Crop a smaller ROI in Fiji if needed. The viewer downsamples only display data for large images, not analysis values.
- The browser-upload option remains limited to 60 MB raw 2D TIFF and 4 million pixels per channel. No 5 GB HTTP upload, batch jobs, or automatic Z-projection. Hosted use is limited to authorized smaller 2D TIFF files.
- Only self-contained LIF containers and conventional TIFF/BigTIFF series are supported. External-reference Leica formats, RGB screenshots, unusual/ambiguous dimensional layouts and unsupported compressed TIFF codecs may require conversion. Additional compression support can depend on installed TIFF codecs.
- Local file paths refer to the server machine, not a remote user's device. This mode deliberately requires RETINAQUANT_ENABLE_LOCAL_FILES=1 and a loopback server address. Keep it disabled for hosted/shared applications; the app has no authentication, persistence, filesystem isolation or multiuser protection. Do not expose local mode via proxies/tunnels. Never upload unpublished research to unapproved services. No original research data is bundled in this repository.
- GitHub: keep repository private pending lab approval; .gitignore excludes common microscopy/result files and virtual environments.

## V1 compatibility and validation
The synthetic demo and small TIFF workflow are unchanged. Prior original notebook counts: 181 GCL nuclei, 25 predicted EdU+, 134 predicted Rbpms+, 10 double-positive candidates, 12 separate extra-GCL Rbpms signal objects. V1.1 has not reproduced those counts on the original raw microscopy data yet. Choose the corresponding raw series and preset, run with defaults, and compare with your existing CSV. Previous review decisions are not prefilled. Review IDs are run-specific. If results differ, investigate data/channel/plane assignment and package versions before using on other samples.

## Methods and limitations
- Regional Otsu; connected components area ≥5 pixels; distance-transform local peaks spaced ≥3 px; 8-connected watershed.
- Nuclear EdU intensity >400, positive fraction ≥0.10; Rbpms ring intensity >570, positive fraction ≥0.30; nearest-nucleus exclusive ring up to 3 px.
- 200-pixel tile cores, 12-pixel padding; GCL band ±30 px, vertical crop margin 8 px; centroid inclusion as in the original notebook. Tile overlap reduces but does not eliminate segmentation inconsistencies.
- Extra-GCL Rbpms objects are a separate marker-first pass (global Otsu, filled holes, area ≥20, watershed spacing 3). These are fluorescence objects, not confirmed cells, and cannot be added directly to nuclear GCL counts.
- Additional raw fluorescence features support future ML. Empty rings have missing Rbpms fraction and a negative automated flag per the original rule.
- The GCL is manually defined, not automatically detected. Measurement rings are approximate, not cell membranes. EdU alone does not establish regeneration.
- Prediction-assisted visual review is not independent ground truth. Independently annotate multiple fish including missed nuclei to validate the model; parameters calibrated on one sample may not transfer.
- Review state is in memory. Download outputs before changing parameters, closing the app or running again.

## Tests
Run `python -m unittest discover -s tests -v` inside the dependency environment.
For local UI tests explicitly set STREAMLIT_SERVER_ADDRESS=127.0.0.1 before running. Tests cover V1 core algorithm and review, local-access gating, raw LIF frame selection using a synthetic binary fixture, TIFF (compressed/uncompressed) selection, metadata validation and exports. Separate sparse >5 GB tests were performed in the development environment. No actual lab LIF has been tested.
