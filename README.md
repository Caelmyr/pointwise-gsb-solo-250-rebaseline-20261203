# EmitterLedger

EmitterLedger measures fixed, intermittent points of light on an inert optical target. It opens original 16-bit camera movies and separate detector, point-spread and fixed-mark observations. It records subpixel positions with uncertainty, checks whether a patch supports overlapping sources, and compares stationary point evidence across exposures and visits.

## Start

Run `./start.sh` with Docker Compose and open [the local workbench](http://127.0.0.1:20653/). The `emitterledger-253-data` Docker volume keeps original inputs and saved findings. Use `./start.sh stop` to stop the service, and `/health` to check readiness. For a separate local instance, set `EMITTERLEDGER_HOST_PORT` and `EMITTERLEDGER_VOLUME`.

Docker builds from a pinned Python 3.11 image using `requirements.lock`. When the pinned Linux wheels are available in `.wheelhouse` and the base image is already present, the build runs without network access.

## Measure an image

Open **Sparse film · reference visit** for the default camera movie. Click an original image point to see its count and native counter, or download the retained detector window and time trace. The result pane holds the numeric image layers and CSV summaries.

| Panel | Measurement | What it reports |
| --- | --- | --- |
| Capture | Inspect original detector frames | Native counts, original exposure counter, independent mask and supported codes |
| Capture | Calibrate dark and flat independently | Dark baseline, relative gain and a held-out original illumination level |
| Localize | Find significant optical point candidates | Local signal, threshold support and native candidate centres |
| Localize | Fit subpixel positions and precision | Pixel-integrated elliptical fits, native residual and positional uncertainty |
| Localize | Compare one or two physical point sources | Same-window comparison and adopted count given support and evidence |
| Calibrate | Fit the independent point-spread sweep | Measured width response for each detector axis and reserved depth errors |
| Calibrate | Estimate signed optical depth | Same-frame calibrated depth, unresolved regions and uncertainty |
| Calibrate | Transfer coordinates from stationary marks | Time-specific motion, independent marker residuals and unsupported periods |
| Calibrate | Qualify the spatial reference footprint | Native camera area inside contributing marks, maximum mark distance and independent witness decisions |
| Calibrate | Qualify dual-zone local anchor footprint | Two-time left/right mount amplitudes, corner translations, one-pulse split budget and local witness, swapped-return 1000 nm ruler spacing with confirm/return/pending decisions |
| Review | Associate repeated stationary point evidence | Candidate physical sites, separate repeat options and original frame lineage |
| Review | Verify independent spatial resolution | Independent Fourier ring correlation, cutoff and physical ruler when declared |

For the **Close pair** sample, enter (30.3, 26.1) and (32.5, 26.47) as the two starting positions on frame 0. On the **Depth array** sample, the point-spread sweep has separate training and holdout exposures. For the spatial check, open **Ruler pattern · first optical visit** and **Ruler pattern · independent optical visit**, select one as the current source and one under **Independent observation**. For a quicker teaching run, use `{"last_frame":36}` under **Advanced parameters**. The same physical scale is needed for an independent comparison.

The source comparison retains both residual images when neither candidate qualifies and reports zero supported sources. For **Fixed landmarks · non-affine focal-plane return**, use **Qualify the spatial reference footprint** at frames 0, 24 and 37. Frame 0 has independently witnessed coverage. Frames 24 and 37 show why a geometric footprint can survive while the independent witness rejects a global position transfer. Frame 37 uses two actual surrounding fixed-mark exposures. The footprint reports transfer support, including the measured error that prevented adoption.

### Dual-zone local anchor order (`data/local-anchor-inputs`)

The teaching pack `scene-11.zip` is a dual-zone objective with two horizontal mount bulges. Counters 1001 (`[1,1]` drives) and 1002 (`[1,-1]`) each expose the four outer corner marks and the bridge mark; counter 1003 (`[0.8,0.6]`) is the working frame whose camera channel holds the four film micro-points while only the outer corners remain in the fiducial channel. The work card `work-card.json` declares the quartic bulge kernels, centres, radius, the 0.20 px check tolerance, the 6000 e pulse budget with a 3600 e per-signed-zone floor, the 1000 nm per-zone ruler pair and the 1350 nm spacing limit.

Open **Calibrate → Qualify dual-zone local anchor footprint** with `scene-11` as the source. The engine (`emitterledger/local_anchor.py`) fits one constant left and one constant right amplitude **only** from the two calibration originals: the four corners give each time's rigid translation, and the bridge gives that time's combined two-zone term; the two drive pairs separate the amplitudes. The current working corners give the working translation, and the working micro-points are inverted back to film-local reference coordinates with the full kernel model. Every original counter/time, mark read, precision, model residual and origin is kept in the report and the frozen finding.

The one split pulse cannot sign both zones from one ratio: both gates would need `r ≥ 0.60` for the left share and `r ≤ 0.40` for the right share of 6000 e. The replaceable pulse originals `pulse-81.zip` (declared ratio 0.8) independently witnesses the **left** local mark (≈4800 fitted e, ≈0.01–0.02 px model deviation) and `pulse-82.zip` (ratio 0.2) witnesses the **right** mark (≈4772 e). The pulse is used only for its local position and the actual split read; it never refits the amplitudes. Choose the adopted zone and its installable pulse original in the panel, then bind one swapped return (`return-21/34/57.zip`): its first camera frame is the film points and its second frame is the two ruler marks; each zone uses only its own two ruler marks (1000 nm) to convert its restored specimen pair. `return-21` reads complete ruler pairs at ≈10 reference px (≈1200 nm, confirmed), `return-34` has ≈8 px rulers (≈1500 nm, over the limit → returned), and `return-57` has its partner ruler marks under the original support mask (→ pending supplement). Save the adopted order; it reopens and reproduces from the bound originals, and its Evidence ZIP carries all bound captures. Choosing another pulse, zone or return and running again recomputes from those current originals. The command-line equivalent `python scripts/local_anchor_order.py` recomputes the full pulse×return×zone matrix and writes `data/local-anchor-outputs/local-anchor-decision.json`. Ordinary affine transfer, original-support previews and the legacy footprint reports remain available and reproducible unchanged.

Type a finding name and save. Reopen it from the left rail to reproduce from its original observations. **Numerical ZIP** keeps the floating-point layers and support flags. **Evidence ZIP** also holds the exact original bytes, reports and rendered previews. **Exchange** checks an evidence archive by recalculating the measurement and can restore the original finding to an independent library.

## Sources and measurement limits

- Nine built-in samples simulate a numerical detector observing stationary inert emitters. Dark, flat, point-spread and fixed-marker views are separately generated. Frame IDs, exposure timing, stage markings and masks belong to each individual teaching visit. The software carries the label **Procedural teaching observation** on the original and its exported evidence.
- Single- or multi-page unsigned 16-bit grayscale TIFF imports retain the exact uploaded file and page order. Raw TIFF imports are labeled imported observations of unspecified origin and remain in native detector units. Native observation ZIPs carry `observation.json` and its SHA-256 inventory of C-order numeric NPY arrays in `observations/`. For calibrated runs the manifest can declare independent masks, original frame counters/times, measured sensor values, point-spread sweep stages, named optical field, and fixed-marker references. `emitterledger/native.py` validates the format and `teaching.py` creates inspectable examples.
- Intake is bounded to 32 MiB of source bytes, 64 MiB expanded, 480 frames, 320 pixels per axis and 9 million cells per array. Temporal measurements have a 140-frame budget per selected interval. Local Gaussian PSF models return conditional uncertainty. Static association assumes repeated detections can be compared in a supported coordinate system. A no-crossing Fourier result records unavailable cutoff and the measured spectral support.
- The EPFL dataset index and the associated papers are background for independent point-spread calibration and stochastic optical reconstruction. The included data were generated specifically for this inert optics workbench. [EPFL microscopy reference datasets](https://bigwww.epfl.ch/srm/dataset/index.html)
