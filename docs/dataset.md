# Dataset Notes

## Primary dataset choice

`Northwestern-UCLA Multiview Action 3D Dataset`

Why this is the current primary choice:

1. It contains synchronized `RGB`, `depth`, and skeleton data.
2. It was captured simultaneously by three Kinect cameras.
3. It is much smaller and more realistic for local experimentation than `NTU RGB+D`.
4. It is suitable for demonstrating the difference between `RGB` and `RGBD` models on the current machine.

Current working facts:

1. Reported size: `1494` sequences.
2. Number of action classes: `10`.
3. Common protocol used in later work: train on the first two views and test on the third view for cross-view evaluation.
4. Official download is split into multiple parts hosted from the dataset author's page.
5. Local manifest build found `1493` valid RGBD samples after pairing and validation.

## Official source

1. Dataset page: `https://wangjiangb.github.io/my_data.html`
2. Download parts:
   `http://users.eecs.northwestern.edu/~jwa368/data/multiview_action.tgz.part-aa`
   through
   `http://users.eecs.northwestern.edu/~jwa368/data/multiview_action.tgz.part-ap`
3. Official page text states that the dataset contains synchronized `RGB`, `depth`, and `human skeleton` data captured simultaneously by three Kinect cameras.

## Action classes

1. `pick_up_with_one_hand`
2. `pick_up_with_two_hands`
3. `drop_trash`
4. `walk_around`
5. `sit_down`
6. `stand_up`
7. `donning`
8. `doffing`
9. `throw`
10. `carry`

## Local storage layout

1. Raw split archives: `data/raw/downloads/nwucla/`
2. Reassembled archive: `data/raw/downloads/nwucla/multiview_action.tgz`
3. Extracted dataset root: `data/raw/nwucla/multiview_action/`
4. Full manifest: `data/manifests/nwucla_manifest.csv`
5. Quick subset manifest: `data/manifests/nwucla_quick_subset_manifest.csv`

## Download metadata

1. Metadata file: `data/raw/downloads/nwucla/download_metadata.json`
2. Reassembled archive size: `16776220841` bytes
3. Reassembled archive SHA256:
   `3661bdb1360856bc2ae0a1a35031a5653e1d9454abe9f2fb2aa93ce5173cd66f`

## Split protocol used in this repository

1. `view_1` and `view_2` are used as training sources.
2. `view_3` is used as the test source.
3. A validation split is carved deterministically out of the training views.
4. Full manifest counts:
   train `819`, val `207`, test `467`
5. Quick subset counts:
   train `40`, val `40`, test `40` per subset manifest total `120`

## Notes on license and usage

1. The official page provides download links and dataset description, but it does not show an explicit standalone software-style license text.
2. Treat the dataset as an academic research dataset.
3. Keep citation and attribution to the dataset authors in any report or presentation.

## Backup dataset choice

`MSR DailyActivity3D`

Backup role:

1. Can be used for smoke tests if the primary dataset is temporarily unavailable.
2. Should not be the main RGBD comparison benchmark because the RGB and depth channels are not strictly synchronized.

## Optional scale-up dataset

`NTU RGB+D 60 / 120`

Use this only after the full pipeline is stable, because it is significantly larger and heavier for local storage and training.

## To be filled during download stage

1. Download date completed: `2026-04-06`
2. Source URLs documented above
3. Archive names and checksums documented above
4. Storage layout documented above
