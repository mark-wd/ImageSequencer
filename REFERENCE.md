# Image Sequencer - Technical Reference (v1.2.0)

This document describes the current implementation and runtime behavior through v1.2.0, with special emphasis on the app's four major functional pillars:

1. **Sequence preparation and safe batch rename**,
2. **Duplicate analysis and cleanup through Deduplicate + Advanced Dedupe**,
3. **Automatic Sorting of Discovered images into reviewable visual groups**, and
4. **Set Analysis for comparing two collections and consolidating them into one folder**.

- License: **Mozilla Public License 2.0**
- Author: **[Mark W. Datysgeld](https://linkedin.com/in/markwd/)**

---

## Runtime layout

```text
main/
├── main.py
├── requirements.txt
├── requirements-build.txt
├── core/
│   ├── app_paths.py
│   ├── background_jobs.py
│   ├── config_manager.py
│   ├── config_schema.py
│   ├── duplicate_match_modes.py
│   ├── exceptions.py
│   ├── models.py
│   ├── path_utils.py
│   └── services/
│       ├── automatic_sorting.py
│       ├── base_name_guesser.py
│       ├── bulk_duplicate_finder.py
│       ├── color_identity.py
│       ├── duplicate_finder.py
│       ├── face_identity.py
│       ├── file_move_service.py
│       ├── image_discovery.py
│       ├── image_feature_cache.py
│       ├── image_preview.py
│       ├── people_recognition.py
│       ├── rename_executor.py
│       ├── rename_planner.py
│       ├── seriation.py
│       ├── set_analysis.py
│       ├── subject_analysis.py
│       └── trash_service.py
├── face_models/
└── ui/
    ├── action_bar.py
    ├── app_identity.py
    ├── assets/
    ├── dialogs.py
    ├── main_window.py
    ├── strings.py
    ├── thumbnails.py
    ├── tooltips.py
    └── typography.py
```

Project root launchers:
- `image_sequencer.py` (cross-platform Python launcher)
- `ImageSequencer.pyw` (Windows GUI convenience launcher)
- `ImageSequencer.bat` (Windows console troubleshooting launcher)

Runtime target status:
- Windows is currently the most tested target.
- The runtime internals are intended to support source execution on macOS and Linux.
- Cross-platform packaging/distribution is less mature than runtime support.

Python 3.10 or newer is required. Dependencies (`main/requirements.txt`):
- `PySide6>=6.5.3`
- `Pillow>=10.3.0`
- `Send2Trash>=1.8.0`
- `opencv-python-headless>=4.12,<5`, used only by Automatic Sorting to recognize faces in the People content type. The app runs without it and then tells people apart by color alone

`main/face_models/` holds the two models OpenCV runs for that, both from the OpenCV Model Zoo and each next to its license text: the YuNet face detector (MIT) and the SFace face recognizer (Apache 2.0).

Install dependencies:

```sh
pip install -r main/requirements.txt
```

---

## Product shape

The app has four user-facing tracks:

### 1) Sequence workflow

- Open a folder and discover supported files
- Move images between **Discovered** and **Sequence**
- Reorder them safely
- Optionally let **Guess base name** suggest a base name from the folder and file names (`core/services/base_name_guesser.py`)
- Preview rename plan
- Execute validated rename

### 2) Duplicate-management workflow

- Use **Deduplicate** in the Discovered pane for current-folder cleanup
- Use **Advanced Dedupe** from the toolbar for multi-folder, review-first duplicate analysis
- Confirm duplicate losers before moving them to OS trash

### 3) Automatic Sorting workflow

- Analyze the images currently in **Discovered**
- Preserve the normal similarity calculation while using a separate, conservative chromatic-tone rescue pass for near-threshold relationships
- After membership is fixed, arrange each group as a progression using the existing similarity score: a nearest-neighbor path and a spectral sweep (`core/services/seriation.py`) compete, and the one that reads as the cleaner progression wins
- Retain discovery order when the proposed path does not improve average adjacent similarity meaningfully, or when discovery order is already the cleanest progression
- Join groups end to end when they are consecutive pieces of one gradual progression (a long pan or walk that the grouping threshold cut apart); groups that merely look alike stay separate
- Estimate the subject of each group from small thumbnails with Pillow only (`core/services/subject_analysis.py`): what changes against the group's shared background under a fixed viewpoint, or what stands out from a plain backdrop. No estimate means the group keeps its visual order
- Keep frames together when their subjects share a distinct palette, as with a change of wardrobe against the same backdrop.
- Within each block, follow the subject’s movement across the frame or toward the camera. When movement is unclear, a consistent change in the share of pixels matching the subject’s skin tone can guide the order, from low to high. The same measure can order distinct blocks. Visual continuity provides the fallback.
- When capture context is enabled, capture time, GPS location, and filename family add small weights to the pair similarity score; visual features carry most of the weight
- Choose the direction of an arranged group by majority over all image pairs: reliable capture times when available, otherwise discovery order. Direction can reverse a group but never reorders it
- **General** uses all of these cues. **Animation** follows visual continuity and movement and can join consecutive scenes. **People** forms scenes across frame orientations, skips scene joining, and groups portraits by who appears in them.
  - The bundled face models check other orientations when an upright detection is uncertain (`core/services/face_identity.py`). Recognition requires recurring faces, excludes small background faces, and keeps people in the same frame distinct. Weak matches need more examples. See `core/services/people_recognition.py`.
  - Solo portraits and recurring combinations each form a group across locations. Groups with people in common sit together. Combinations seen only once share a final group.
  - A frame with no recognized face can join a group if its three closest color matches in the scene agree. Remaining frames are grouped by color within each scene. This also works when face recognition is unavailable.
  - Color matching emphasizes distinctive colors around the subject and downweights colors shared across the scene. Coarse area estimates accommodate changes in framing. Group shots sit near the corresponding portraits, and a group can split again if distinct palettes emerge (`core/services/color_identity.py`).
  - Within each group, frames with similar subject palettes stay together. Movement and changes in tone can refine the sequence.
  - For a face-based tone estimate, the sorter samples the largest face and measures the fraction of a region below it that matches its skin tone. If enough frames have readings and the spread is clear, it can order frames by increasing share and blocks by their median. A missing reading within a block takes the value of the closest color match. A narrow spread leaves the tone cue inactive. Sparse readings fall back to the subject estimate.
- Choose Tight, Balanced, or Broad grouping strength
- Cache extracted image features and face descriptions in the app-data folder so unchanged images analyze faster on later runs
- Review suggested visual groups as thumbnail strips
- Reorder whole group blocks before applying
- Append approved groups to **Sequence** without rearranging existing Sequence items
- Leave uncertain or unreadable images in **Discovered**

### 4) Set Analysis workflow

- Choose the folders that make up **Set 1** and **Set 2**
- Review which images are shared, which exist in only one set, and which are lesser duplicates
- Promote a different survivor for any cluster and arrange the final order
- Consolidate the survivors into one flat destination folder and send the lesser duplicates to OS trash

These four tracks share UI state and can be used independently or together.

---

## User workflow (released)

1. Open a folder and discover images.
2. Optional: click **Deduplicate** in Discovered for quick cleanup in the current tray.
3. Optional: click **Advanced Dedupe** in the toolbar for multi-folder duplicate review, or **Set Analysis** to merge two collections into one folder.
4. Optional: run **Automatic Sorting**, review proposed groups, and apply them to Sequence.
5. Move other files from **Discovered** to **Sequence**.
6. Reorder Sequence (strict thumbnail drag/drop, or the Move Before and Move After buttons).
7. Optional: right-click any file in either pane and choose **Open with associated app**.
8. Preview rename plan.
9. Execute rename.

Only files currently in **Sequence** are renamed.

---

## External drop contract (folder-only MVP)

- Dragging a folder from the platform file manager and dropping anywhere in the app window is supported.
- The first dropped valid folder becomes the active folder.
- Dropping a folder always replaces the currently loaded folder state.
- With **Guess base name** enabled, successfully loading a different folder refreshes the base name from the new folder and its images, including when the previous name was manually edited. Reloading the same folder preserves manual edits. With guessing disabled, loading a folder preserves the existing base name.
- Drops that do not contain a valid folder are ignored.
- Multi-folder composition through direct drag/drop is intentionally out of scope.
- Multi-folder duplicate work is handled by the dedicated **Advanced Dedupe** flow instead.

---

## Transfer-list contract

The two panes are intentionally disjoint:

- **Discovered** and **Sequence** never share the same item simultaneously.
- Moving an item to Sequence removes it from Discovered.
- Removing from Sequence returns it to Discovered.
- Returned items are normalized by original discovery rank.

---

## Duplicate-management subsystem

Duplicate handling is a dedicated subsystem shared by three workflows.

### Shared duplicate-analysis kernel contract

- The app maintains a **single duplicate-analysis kernel** in `core/services/duplicate_finder.py`.
- **Discovered > Deduplicate**, **Advanced Dedupe**, and **Set Analysis** all use that same kernel for:
  - Exact matching via SHA-256,
  - Perceptual hashing via aHash + dHash,
  - Luma-based SSIM-style confirmation,
  - Duplicate clustering,
  - Deterministic keeper selection,
  - Duplicate-group output formatting.
- The workflows differ mainly in **input scope**, **review behavior**, and **scan budgeting**, not in duplicate judgment math.
- A file is analyzed once even when it is listed under several spellings (overlapping source folders, a junction or symlink, a mapped drive, different letter case), so it can never be reported as a duplicate of itself.

### Detection model

- Exact duplicates are identified by `file_size + SHA-256`.
- Near-duplicate candidates are preselected through Hamming-distance neighborhood checks over perceptual hashes.
- Advanced Dedupe provides Strict (97%), Lenient (93%), and Similar (85%) confidence presets; Similar is intended for burst shots, exposure changes, and slight framing differences that remain fundamentally the same image.
- Near-match confirmation uses a weighted confidence score combining:
  - Hash similarity, and
  - Luma/SSIM-style structural similarity.
- Match modes map to (`core/duplicate_match_modes.py`):
  - `strict` => threshold `0.97`
  - `lenient` => threshold `0.93`
  - `similar` => threshold `0.85` (Advanced Dedupe only)

### Keeper selection contract

Keeper selection is deterministic and rule-driven.

Depending on workflow/configuration, the chooser can prefer:

1. Files that appear to belong to a numbered sequence,
2. Higher resolution,
3. Less lossy compression,
4. Larger file size,
5. A name without a copy marker such as `copy`, `duplicate`, or `(2)`,
6. Stable lexical path order.

For simple Discovered dedupe, the effective emphasis is still “keep the best version automatically.”
For Advanced Dedupe, the same reasoning is surfaced more explicitly in review UI.

### Discovered dedupe contract

- A **Deduplicate** action is available on the Discovered pane.
- Scope is limited to the currently discovered image tray.
- The flow is optimized for quick cleanup with minimal ceremony.
- On confirmation, duplicate losers are sent to OS trash.
- Only successfully trashed files are removed from the Discovered tray.
- Failures are surfaced to the user and those files remain in place.
- Pairwise work can be bounded by `max_pairwise_checks`.

### Advanced Dedupe contract

- An **Advanced Dedupe** action is available in the main toolbar beside **Settings**.
- Internally, some code/config identifiers still use `bulk_dedupe` naming for continuity, but the user-facing feature name is now **Advanced Dedupe**.
- It supports **multi-folder** input.
- It scans across all selected source folders and then applies the shared duplicate-analysis kernel.
- Keeper selection can be biased by deterministic rules such as:
  - Numbered sequence preference,
  - Higher resolution,
  - Less lossy compression,
  - Larger file size.
- The workflow is **review-first**:
  1. collect source folders,
  2. run duplicate analysis,
  3. build a consolidated action plan,
  4. present a review dialog,
  5. on confirmation, move duplicate losers to OS trash.
- The feature stores its own defaults in config under `file_handling.bulk_dedupe`.
- Scan scope is bounded by configurable limits such as:
  - max total files,
  - max near-duplicate pairwise checks.
- If limits are reached, the result is marked truncated and the UI warns that some matches may remain unreviewed.

### Background execution contract

- Duplicate scans run in background workers via `core/background_jobs.py`.
- UI progress is reported in phases such as:
  - Feature extraction,
  - Comparisons,
  - Folder scanning for Advanced Dedupe,
  - Trash progress.
- Cancellation requests propagate through worker cancel callbacks and raise `OperationCancelledError` where appropriate.

### Trash / safety contract

- Duplicate losers are moved through the centralized trash service in `core/services/trash_service.py`.
- The intended deletion path is reversible OS trash behavior, not immediate permanent deletion.
- UI state is only updated for successfully trashed files.
- Cancelling a trash batch stops it; files already trashed by then are still removed from UI state.

---

## Set Analysis subsystem

Set Analysis compares two collections, keeps one best version of everything, and consolidates the result into a single folder.

### Input and analysis contract

- A **Set Analysis** action is available in the main toolbar.
- Each set is a list of folders; folders can be added through the dialog or by dragging them onto a list.
- Options mirror Advanced Dedupe (subfolders, near duplicates, max total files, max pairwise checks, keeper rules), with Strict and Lenient match modes.
- `core/services/set_analysis.py` runs the shared duplicate-analysis kernel over the files of both sets together.
- A file reachable from both sets is attributed to Set 1 only.
- If a limit is reached, the result is marked truncated and the UI warns that some matches may remain unreviewed.

### Classification contract

Every file receives exactly one classification:

- **Best** (green): the survivor of a cluster whose members come from both sets.
- **Exclusive** (blue): a file with no match, or the survivor of a cluster whose members all come from one set.
- **Duplicate** (magenta): every other member of a cluster.

### Review contract

- The review dialog lists both sets as color-coded thumbnails, with a **Final set** strip of the survivors.
- Selecting a duplicate and swapping it makes it the survivor of its cluster; the previous survivor becomes a duplicate.
- The Final set strip can be reordered by dragging.

### Consolidation contract

- Survivors are moved into one flat destination folder, which defaults to a `<first source folder> - Consolidated` folder beside the first source folder.
- A survivor keeps its filename when that name is free in the destination. Otherwise ` [Set N]` is appended, followed by a counter if that name is also taken.
- Survivors are moved first through `core/services/file_move_service.py`. If any move fails or the operation is cancelled, every completed move is undone and nothing is trashed.
- Only after all moves succeed are the duplicates sent to OS trash.
- The destination folder can be loaded into the main window afterwards (`open_after_consolidation`).

---

## Thumbnail loading contract

- Thumbnails for **Discovered** and **Sequence** are decoded on background threads by `ui/thumbnails.py`, so loading a folder, resizing the window, or changing the thumbnail size never waits on image decoding.
- An item shows a blank tile, or the icon it already has, until its thumbnail for the current size arrives.
- Loading another folder or changing the icon size cancels decodes that are no longer needed.

---

## Video file contract

- **Show video files** lists videos in **Discovered** for reference, using the configured video extensions.
- Video items cannot be dragged or moved into **Sequence**, so they are never renamed, deduplicated, or sorted.

---

## Context menu contract (both panes)

- Right-click is supported on **Discovered** and **Sequence** panes.
- **Open with associated app** opens the clicked file in the OS-associated external app. It does **not** alter sequence/discovered membership or rename workflow state.
- **Move to Trash** is offered on **Discovered** only. It acts on the whole selection when the clicked item is selected, otherwise on the clicked item alone.
- Only successfully trashed files are removed from the Discovered tray; failures are reported and their items stay.

---

## Thumbnail reorder contract (strict mode)

Sequence uses strict deterministic reordering:

- Drag/drop is accepted as internal move operations.
- Drop target resolves to a canonical insertion index.
- Right/bottom whitespace resolves to one trailing append slot.
- Gap/corner heuristics support intuitive before-insert behavior.
- Post-drop reconstruction preserves stable ordering and avoids item-loss edge cases.

---

## Rename safety guarantees

- Rename plan is validated before execution.
- Duplicate/conflicting targets are blocked.
- Targets must stay in their source folder and be valid Windows file names, on every platform, so a base name or separator cannot carry a path, drive prefix, forbidden character, or reserved device name such as `CON`.
- A file that appears at a target after validation stops the rename and rolls it back instead of being replaced.
- Two-phase rename strategy is used to reduce collisions.
- Rollback manifest writing is controlled by settings (`rollback_manifest_enabled`).
- When enabled, manifests are written to the app rollback directory with filenames like:
  - `.image_sequencer_rollback_*.json`

---

## Configuration

Settings are persisted in `config.json` inside the platform's application-data folder (`core/app_paths.py`):

| Platform | Folder |
| --- | --- |
| Windows | `%LOCALAPPDATA%\ImageSequencer\` |
| macOS | `~/Library/Application Support/ImageSequencer/` |
| Linux | `${XDG_CONFIG_HOME:-~/.config}/ImageSequencer/` |

The same folder holds `startup-error.log` when the launcher records a startup failure, the Automatic Sorting feature cache (`automatic-sorting-features.sqlite3`), and the `rollback/` directory. If `config.json` cannot be parsed, the app starts with defaults and keeps the unreadable file as `config.json.invalid`.

Persisted settings include:

- Window dimensions
- Thumbnail size
- Supported image formats
- Video display toggle and supported video formats
- Recursive search toggle
- Max file count
- Naming parameters, including the Guess base name toggle
- Rollback manifest toggle
- Discovered dedupe controls (`enabled`, `include_near_duplicates`, `match_mode`, `max_pairwise_checks`)
- Advanced Dedupe controls under `file_handling.bulk_dedupe`, including:
  - Recursive search,
  - Near-duplicate toggle,
  - Match mode,
  - Max total files,
  - Max pairwise checks,
  - Keeper-rule preferences.
- Set Analysis controls under `file_handling.set_analysis`, including:
  - The same scan and keeper-rule options as Advanced Dedupe,
  - Whether to open the destination folder after consolidation.
- Automatic Sorting preferences under `file_handling.automatic_sorting`:
  - Content type,
  - Grouping strength,
  - Capture-context usage.

Advanced Dedupe source folders and Set Analysis folders are kept only for the current session. They are omitted from saved settings; values from older configuration files are ignored and removed on the next save. Load Folder starts in the operating system's Downloads folder, falling back to the home folder if Downloads is unavailable. The starting-directory setting has been removed, and older saved values are also discarded.

Defaults are anchored in `core/config_schema.py` and merged by `core/config_manager.py`.

---

## UI copy and tooltip contracts

- User-facing labels and messages are anchored in `ui/strings.py`.
- Tooltip text is anchored in `ui/tooltips.py`.
- UI layers consume these contracts rather than scattering literals inline.
- Feature naming should remain consistent with the shipped product language:
  - **Deduplicate** = quick current-tray cleanup
  - **Advanced Dedupe** = multi-folder review-first duplicate analysis

---

## Default supported image extensions

Default discovery formats:

- `jpg`, `jpeg`, `jpe`, `jfif`
- `png`, `webp`
- `bmp`, `gif`
- `tif`, `tiff`

Default video formats (shown only when **Show video files** is enabled):

- `mp4`, `mov`, `mkv`, `avi`, `webm`, `m4v`, `wmv`, `mpg`, `mpeg`
