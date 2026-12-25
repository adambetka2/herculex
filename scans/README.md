# scans

The `scans` package lists the available scans and downloads them (stage 1).

| Folder | Contents |
| --- | --- |
| `catalog/` | Indexes the Vesuvius Challenge open-data bucket and dl.ash2txt.org, and chooses the scan to survey for each scroll. |
| `transfer/` | Fetches OME-Zarr levels by byte range into brick stores, mirrors published products, and fetches fragments. |
| `chunks/` | Reads and caches OME-Zarr chunks for CT box queries, synthetic realism, and slab sampling. |

These tools write to the following folders in the library:

| Folder | Contents |
| --- | --- |
| `catalog/` | The scan catalog and the product inventories. |
| `cache/bricks/SCROLL/STORE/` | CT bricks fetched for a read; each store is removed once it's read. `HERCULEX_BRICKS` moves this cache. |
| `published/open_data/` | A mirror of the products published in the open-data bucket. |
| `published/dl_ash2txt/` | A mirror of the products that only dl.ash2txt.org holds. |

The chunk store keeps its chunks in the outputs folder's `cache/chunks/`; `HERCULEX_CHUNKS` moves it.

All downloads share one network link. Run long fetches as board jobs with `--link`.

## Scans published only in the compact format

The scans added to the bucket on 22 and 23 December 2026 exist only as Zarr 3 with the `vc-delta3d` codec, which the
readers here do not open. Put `compact-scans` before any command to run it on them:

```sh
pip install numpy 'vc-delta3d>=0.3.2'
./run.sh compact-scans --refresh --list
./run.sh compact-scans unwrap --mode wsm SCROLL:SCAN
```

A small server on `127.0.0.1` decodes the chunks that the command asks for and hands them out in the plain layout. While
it runs, the scan catalog lists each of those scans with a plain `ome-zarr` product. Nothing is converted on disk, and
other scans are read from the bucket as before. Without a command the server stays up until Ctrl-C, which is what queued
jobs need.

- `--refresh` downloads the scan catalog again. You need it once if yours is older than the scans.
- The decoder needs Python 3.12 or newer. Install without `--user`, because HerculeX starts Python with `-I`, which
  hides those packages.
- For two commands at once, start `./run.sh compact-scans` alone and leave it running, then run both.
- Name the scan. While the server runs, a bare scroll name can choose a new scan over an old one.
- These scans have no published umbilicus or m7 prediction yet. Set the curl, provide `sheet/axis.json`, and use
  `--mode wsm` or pass `--m7`. For a rebuilt scan, start from the `curl.json` and `sheet/axis.json` of the old one: the
  papyrus moved by less than 2 voxels sideways and less than 80 along the height.
- Keep the default port. The scan's address is part of a unit's signature, so another one traces finished units again.
- `./run.sh compact-scans --remove` cleans the catalog after a crash.
