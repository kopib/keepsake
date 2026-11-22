"""Photo folder scanning, burst deduplication, sharpness filtering, and video selection."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from keepsake._config import IngestConfig, VideoClipSpec
from keepsake._image_io import ensure_heif_support
from keepsake._logging import get_logger
from keepsake._metadata import extract_photo_record, extract_video_record, hamming_distance
from keepsake._models import Manifest, PhotoRecord, TripChapter

logger = get_logger(__name__)


def discover_image_files(root: str | Path, config: IngestConfig) -> list[Path]:
    """Find supported image files under `root`, sorted deterministically."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Photo directory not found: {root_path}")

    exts = {ext.lower() for ext in config.extensions}
    iterator = root_path.rglob("*") if config.recursive else root_path.glob("*")
    files = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(".")
    ]
    return sorted(files)


def discover_video_files(
    root: str | Path,
    config: IngestConfig,
    *,
    skip_stems: set[tuple[Path, str]] | None = None,
) -> list[Path]:
    """Find supported video files under `root`, optionally skipping Live Photo companions."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Video directory not found: {root_path}")

    exts = {ext.lower() for ext in config.video_extensions}
    iterator = root_path.rglob("*") if config.recursive else root_path.glob("*")
    files: list[Path] = []
    for p in iterator:
        if not p.is_file() or p.suffix.lower() not in exts or p.name.startswith("."):
            continue
        if skip_stems and (p.parent.resolve(), p.stem.lower()) in skip_stems:
            continue
        files.append(p)
    return sorted(files)


def scan_photos(
    root: str | Path,
    config: IngestConfig | None = None,
    *,
    videos_dir: str | Path | None = None,
    video_clips: list[VideoClipSpec] | None = None,
) -> Manifest:
    """Scan a directory of photos (and optional short videos), deduplicate, and curate."""
    cfg = config or IngestConfig()
    files = discover_image_files(root, cfg)

    photo_stems: set[tuple[Path, str]] = (
        {(p.parent.resolve(), p.stem.lower()) for p in files}
        if cfg.skip_live_photo_videos
        else set()
    )

    video_entries: dict[Path, tuple[float | None, float | None]] = {}
    if cfg.include_videos:
        for vp in discover_video_files(root, cfg, skip_stems=photo_stems):
            video_entries[vp.resolve()] = (None, None)

    if videos_dir is not None:
        vdir = Path(videos_dir)
        same_as_photos = vdir.resolve() == Path(root).resolve()
        for vp in discover_video_files(
            vdir,
            cfg,
            skip_stems=photo_stems if same_as_photos else None,
        ):
            video_entries.setdefault(vp.resolve(), (None, None))

    if video_clips:
        for spec in video_clips:
            vp = spec.path.resolve()
            if not vp.exists():
                raise FileNotFoundError(f"Video clip not found: {vp}")
            video_entries[vp] = (spec.start_sec, spec.end_sec)

    video_items = sorted(video_entries.items(), key=lambda kv: str(kv[0]))
    total_items = len(files) + len(video_items)

    workers = cfg.scan_workers if cfg.scan_workers > 0 else min(8, os.cpu_count() or 4)
    records: list[PhotoRecord] = []
    if workers > 1 and total_items > 1:
        ensure_heif_support()

        def _extract_photo(path: Path) -> PhotoRecord:
            return extract_photo_record(
                path,
                camera_time_offsets_hours=cfg.camera_time_offsets_hours,
            )

        def _extract_video(item: tuple[Path, tuple[float | None, float | None]]) -> PhotoRecord:
            vp, (start_s, end_s) = item
            return extract_video_record(
                vp,
                camera_time_offsets_hours=cfg.camera_time_offsets_hours,
                clip_start_sec=start_s,
                clip_end_sec=end_s,
            )

        with ThreadPoolExecutor(max_workers=min(workers, total_items)) as pool:
            if files:
                records.extend(pool.map(_extract_photo, files))
            if video_items:
                records.extend(pool.map(_extract_video, video_items))
    else:
        for path in files:
            records.append(
                extract_photo_record(
                    path,
                    camera_time_offsets_hours=cfg.camera_time_offsets_hours,
                )
            )
        for vp, (start_s, end_s) in video_items:
            records.append(
                extract_video_record(
                    vp,
                    camera_time_offsets_hours=cfg.camera_time_offsets_hours,
                    clip_start_sec=start_s,
                    clip_end_sec=end_s,
                )
            )

    records.sort(key=lambda r: (r.timestamp or "9999", r.path))
    apply_curation(records, cfg)
    meta: dict[str, str] = {"source_dir": str(Path(root).resolve())}
    if videos_dir is not None:
        meta["videos_dir"] = str(Path(videos_dir).resolve())
    return Manifest(photos=records, metadata=meta)


def apply_curation(records: list[PhotoRecord], config: IngestConfig) -> None:
    """Mark blurry images, burst duplicates, and over-long videos in-place."""
    for rec in records:
        if rec.is_video:
            rec.selected_for_mosaic = False
            rec.burst_group_id = None
            src_dur = rec.source_duration_sec
            if src_dur is None or src_dur <= 0.1:
                rec.selected_for_video = False
                rec.pacing_reason = "skipped: unreadable or empty video"
                continue
            has_custom_trim = rec.clip_start_sec is not None or rec.clip_end_sec is not None
            if (
                not has_custom_trim
                and config.max_source_video_sec > 0
                and src_dur > config.max_source_video_sec
            ):
                if config.trim_long_videos:
                    rec.selected_for_video = True
                else:
                    rec.selected_for_video = False
                    rec.pacing_reason = (
                        f"skipped: {src_dur:.1f}s exceeds max_source_video_sec "
                        f"({config.max_source_video_sec:.1f}s)"
                    )
                    logger.debug("Skipping long video %s (%.1fs)", rec.path, src_dur)
            else:
                rec.selected_for_video = True
        else:
            is_sharp = rec.sharpness >= config.min_sharpness
            rec.selected_for_mosaic = is_sharp
            rec.selected_for_video = is_sharp
            rec.burst_group_id = None

    if config.dedup_hash_distance < 0 or len(records) < 2:
        return

    active = [r for r in records if not r.is_video and r.selected_for_mosaic]
    # Greedy burst grouping among nearby records (sorted by timestamp)
    kept: list[PhotoRecord] = []
    next_burst_id = 1
    for candidate in active:
        duplicate_idx = _find_similar_recent(
            candidate, kept, max_distance=config.dedup_hash_distance
        )
        if duplicate_idx is None:
            kept.append(candidate)
            continue

        existing = kept[duplicate_idx]
        # Assign a shared burst_group_id so dynamic video pacing can optionally use rapid frames
        if existing.burst_group_id is None:
            existing.burst_group_id = next_burst_id
            next_burst_id += 1
        candidate.burst_group_id = existing.burst_group_id

        if candidate.sharpness > existing.sharpness:
            existing.selected_for_mosaic = False
            existing.selected_for_video = False
            kept[duplicate_idx] = candidate
        else:
            candidate.selected_for_mosaic = False
            candidate.selected_for_video = False


def select_video_photos(
    manifest: Manifest,
    max_photos: int,
) -> list[PhotoRecord]:
    """Select up to `max_photos` evenly across trips (preserving eligible short videos)."""
    eligible_photos = [p for p in manifest.photos if not p.is_video and p.selected_for_mosaic]
    eligible_videos = [p for p in manifest.photos if p.is_video and p.selected_for_video]

    if max_photos <= 0 or (len(eligible_photos) + len(eligible_videos)) <= max_photos:
        eligible_paths = {p.path for p in eligible_photos} | {v.path for v in eligible_videos}
        for p in manifest.photos:
            p.selected_for_video = p.path in eligible_paths
        return [p for p in manifest.photos if p.selected_for_video]

    # Always preserve user's curated short videos (sampling evenly only if videos alone exceed cap)
    if len(eligible_videos) >= max_photos:
        kept_videos = _sample_evenly(eligible_videos, max_photos)
        selected_paths = {v.path for v in kept_videos}
    else:
        selected_paths = {v.path for v in eligible_videos}
        photo_budget = max_photos - len(eligible_videos)
        if photo_budget > 0 and eligible_photos:
            if manifest.trips:
                selected_paths |= _allocate_across_trips(
                    manifest.trips, eligible_photos, photo_budget
                )
            else:
                selected_paths |= {p.path for p in _sample_evenly(eligible_photos, photo_budget)}

    for p in manifest.photos:
        p.selected_for_video = p.path in selected_paths
    return [p for p in manifest.photos if p.selected_for_video]


def _find_similar_recent(
    candidate: PhotoRecord,
    kept: list[PhotoRecord],
    *,
    max_distance: int,
    window: int = 25,
) -> int | None:
    start = max(0, len(kept) - window)
    for idx in range(len(kept) - 1, start - 1, -1):
        if hamming_distance(candidate.dhash, kept[idx].dhash) <= max_distance:
            return idx
    return None


def _allocate_across_trips(
    trips: list[TripChapter],
    eligible: list[PhotoRecord],
    max_photos: int,
) -> set[str]:
    by_path = {p.path: p for p in eligible}
    trip_buckets = [
        [by_path[path] for path in trip.photo_paths if path in by_path] for trip in trips
    ]
    trip_buckets = [b for b in trip_buckets if b]
    if not trip_buckets:
        return {p.path for p in _sample_evenly(eligible, max_photos)}

    total_eligible = sum(len(b) for b in trip_buckets)
    # Proportional allocation with at least 1 photo per trip (when max_photos >= num_trips)
    quotas = [max(1, round(max_photos * len(b) / total_eligible)) for b in trip_buckets]
    # Adjust quotas down or up so sum matches max_photos
    while sum(quotas) > max_photos:
        largest = max(range(len(quotas)), key=lambda i: quotas[i])
        if quotas[largest] <= 1:
            break
        quotas[largest] -= 1
    while sum(quotas) < max_photos:
        candidates = [i for i, b in enumerate(trip_buckets) if quotas[i] < len(b)]
        if not candidates:
            break
        best = max(candidates, key=lambda i: len(trip_buckets[i]) - quotas[i])
        quotas[best] += 1

    chosen: set[str] = set()
    for bucket, quota in zip(trip_buckets, quotas, strict=True):
        for photo in _sample_evenly(bucket, quota):
            chosen.add(photo.path)
    return chosen


def _sample_evenly(items: list[PhotoRecord], count: int) -> list[PhotoRecord]:
    if count >= len(items):
        return list(items)
    if count <= 0:
        return []
    if count == 1:
        return [max(items, key=lambda r: (r.sharpness, not r.is_portrait))]

    # Divide bucket into `count` chronological windows and pick the strongest shot in each
    chosen: list[PhotoRecord] = []
    n = len(items)
    for slot in range(count):
        start = round(slot * n / count)
        end = max(start + 1, round((slot + 1) * n / count))
        window = items[start:end]
        is_anchor = slot == 0 or slot == count - 1
        best = max(
            window,
            key=lambda r: (
                r.sharpness * (1.15 if not r.is_portrait else 1.0),
                1 if is_anchor else 0,
            ),
        )
        chosen.append(best)
    return chosen
