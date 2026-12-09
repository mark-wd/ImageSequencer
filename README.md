# Image Sequencer

<img src="main/ui/assets/app-icon.png" alt="Image Sequencer icon" width="128">

Turn a folder full of images into an ordered collection. Arrange pictures, rename them in batches, remove duplicates, and bring overlapping collections together, all in one app.

Made for photo books, animation frames, reference boards, comic books, scans, and any image folder that needs sorting. Free, open source, and local: your images stay on your drives.

See the [changelog](CHANGELOG.md) for what's new in 1.2.0.

## The tools

- **Sequence & Rename** — Drag thumbnails into the order you want, choose a base name and numbering, and preview the filenames before renaming. **Guess base name** can suggest a name to start from.
- **Automatic Sorting** groups related images for review. Choose **People** for a portrait session, **Animation** for a storyboard, or **General** for a mixed folder. Adjust the grouping strength, then arrange the suggested groups in your sequence.
- **Deduplicate** — Quickly clean up exact and near duplicates. The app selects the best version to keep and asks before removing the others.
- **Advanced Dedupe** — Search several folders at once. Choose Strict, Lenient, or Similar matching, compare the results, and select which copies to keep before confirming cleanup.
- **Set Analysis** — Compare two image collections to see what they share and what is unique to each. Review the best versions, keep the unique images, and move the final selection into one folder.

You can also scan subfolders, switch thumbnail sizes, show video files for reference, and open files in their usual app. Your settings are remembered between sessions, except for folder selections. Load Folder starts in your Downloads folder.

## Get started

**Windows:** download `ImageSequencer-windows.zip` from the [latest release](../../releases/latest), extract it, and run `ImageSequencer.exe`. No Python installation needed. Windows is the main supported platform; running from source on macOS and Linux is supported on a best effort basis.

1. Drop a folder into the app or click **Load Folder**.
2. Move images from **Discovered** to **Sequence** and arrange them. Use sorting or cleanup whenever you need it.
3. Set your naming options, check **Preview Rename Plan** if desired, then click **Execute Rename**.

Only files in **Sequence** are renamed. Confirmed duplicate removals go to Trash or the Recycle Bin.

Supported image formats include JPEG, PNG, WebP, BMP, GIF, and TIFF.

<details>
<summary>Run from source</summary>

Python 3.10 or newer is required. From the project folder:

```sh
python -m pip install -r main/requirements.txt
python image_sequencer.py
```

On Windows, you can also double-click `ImageSequencer.pyw` after installing the dependencies to launch without a console window. Use `ImageSequencer.bat` instead to see startup errors.

Run the tests:

```sh
python -m unittest discover -s tests
```

Build the Windows app in a fresh virtual environment with 64-bit Python 3.11 or newer:

```bat
python -m pip install --require-hashes --only-binary=:all: -r main/requirements-build.txt
python -m PyInstaller --noconfirm --clean --windowed --name ImageSequencer --icon main/ui/assets/app-icon.ico --add-data "main/ui/assets:main/ui/assets" --add-data "main/face_models:main/face_models" --hidden-import send2trash image_sequencer.py
```

The app is built into `dist\ImageSequencer\`. Distribute that whole folder.

GitHub Actions runs the tests and the same build on every push. Pushing a version tag such as `v1.2.0` also publishes the zipped build as a GitHub release.

Settings and `startup-error.log` are stored in `%LOCALAPPDATA%\ImageSequencer\` on Windows, `~/Library/Application Support/ImageSequencer/` on macOS, and `${XDG_CONFIG_HOME:-~/.config}/ImageSequencer/` on Linux.

</details>

---

By [Mark W. Datysgeld](https://linkedin.com/in/markwd/) · Mozilla Public License 2.0
