# Changelog

## 1.2.0

Changes since 1.1.1.

### Automatic Sorting

- Added **People**, **Animation**, and **General** content types, with grouping and ordering suited to each collection. The selected content type is remembered between sessions.
- Added local face recognition for People sorting, using bundled YuNet and SFace models. Recurring people and combinations can be grouped across locations, with related groups placed together. Processing stays on your computer.
- Improved portrait grouping with checks for rotated faces, conservative identity matching, and color matching for frames without recognized faces. Color matching also provides a fallback when face recognition is unavailable.
- Improved sequence continuity using subject movement, framing, palette, and tone. Similar subject palettes stay together, and consecutive parts of a gradual progression can be joined in General and Animation modes.
- Expanded the feature cache to retain thumbnails and face descriptions for reuse when images have not changed. Existing visual features are recalculated on the first sorting run after upgrading.

### Fixes

- **Guess base name** now refreshes the filename suggestion when a different folder is loaded or dropped into the app, even after the previous name was manually edited. Manual edits remain intact when reloading the same folder, and loading a folder leaves the name unchanged when guessing is disabled.

### Dependencies and packaging

- Added OpenCV for face recognition and included both face models and their license texts in the Windows build.
