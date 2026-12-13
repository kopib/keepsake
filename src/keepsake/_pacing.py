"""Context-aware variable photo pacing driven by audio dynamics and photo metadata."""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from keepsake._audio import AudioTimeline
from keepsake._config import VideoConfig
from keepsake._curate import select_video_photos
from keepsake._metadata import hamming_distance
from keepsake._models import Manifest, PhotoRecord


@dataclass(slots=True)
class PlannedClip:
    """Pacing assignment for a single photo or short video in the timeline."""

    photo: PhotoRecord
    duration_sec: float
    transition_after_sec: float
    role: str
    reason: str
    start_time_sec: float
    energy: float = 0.5
    clip_start_sec: float = 0.0


@dataclass(slots=True)
class PacingPlan:
    """Full variable-pacing timeline across selected photos and short videos."""

    clips: list[PlannedClip]
    total_photo_span_sec: float
    burst_count: int
    standard_count: int
    hero_count: int
    min_clip_sec: float
    max_clip_sec: float
    avg_clip_sec: float
    video_count: int = 0


@dataclass(slots=True)
class _PhotoContext:
    photo: PhotoRecord
    importance: float
    is_anchor: bool
    is_isolated: bool
    is_dense: bool
    sharpness_pct: float
    is_burst_member: bool
    reason_tags: list[str]


def plan_video_pacing(
    manifest: Manifest,
    target_photo_span_sec: float,
    config: VideoConfig,
    *,
    timeline: AudioTimeline | None = None,
    persist_to_manifest: bool = True,
) -> PacingPlan:
    """Assign non-random per-photo durations and transitions from photo + audio context."""
    target_span = max(0.5, float(target_photo_span_sec))
    fps = max(1, config.fps)

    if config.seconds_per_photo is not None or config.pacing_mode == "uniform":
        return _build_uniform_plan(
            manifest,
            target_span,
            config,
            persist_to_manifest=persist_to_manifest,
        )

    photos = _choose_dynamic_photo_pool(
        manifest,
        target_span,
        config,
        timeline=timeline,
    )
    if not photos:
        raise ValueError("No photos available for video pacing.")

    effective_card_mode = config.title_card_mode if config.include_title_cards else "none"
    contexts = _score_photo_contexts(
        manifest,
        photos,
        title_card_mode=effective_card_mode,
    )
    card_indices = _title_card_start_indices(photos, mode=effective_card_mode)
    card_step = (
        max(0.1, config.title_card_sec - min(config.transition_sec, config.title_card_sec * 0.4))
        if card_indices
        else 0.0
    )

    min_d = max(0.15, config.min_clip_sec)
    max_d = max(min_d + 0.2, config.max_clip_sec)
    beats = timeline.beat_times if (timeline and config.beat_sync) else []
    e_lo, e_hi = _energy_bounds(timeline)

    raw_durations: list[float] = []
    raw_transitions: list[float] = []
    raw_clip_starts: list[float] = []
    roles: list[str] = []
    reasons: list[str] = []
    energies: list[float] = []

    photo_elapsed = 0.0
    audio_t = 0.0
    total_audio_span = target_span + len(card_indices) * card_step
    n = len(contexts)
    for idx, ctx in enumerate(contexts):
        if idx in card_indices:
            audio_t += card_step

        remaining_clips = n - idx
        remaining_time = max(min_d * remaining_clips, target_span - photo_elapsed)
        avg_remaining = remaining_time / remaining_clips

        progress = min(1.0, audio_t / total_audio_span) if total_audio_span > 0 else 0.0
        raw_energy = _sample_energy(timeline, audio_t, progress)
        rel_energy = _normalize_energy(raw_energy, e_lo, e_hi)
        beat_density = _local_beat_density(beats, audio_t)
        beat_interval = _local_beat_interval(beats, audio_t)

        if ctx.photo.is_video:
            clip_start, dur, trans, v_reason = _plan_video_clip_window(
                ctx.photo,
                config,
                fps=fps,
                t=audio_t,
                beats=beats,
            )
            raw_clip_starts.append(clip_start)
            raw_durations.append(dur)
            raw_transitions.append(trans)
            roles.append("video")
            energies.append(rel_energy)
            reasons.append(v_reason)
            step = max(0.1, dur - (trans if idx < n - 1 else 0.0))
            photo_elapsed += step
            audio_t += step
            continue

        role, dur, trans, mode_tag = _assign_slot(
            ctx,
            energy=rel_energy,
            beat_density=beat_density,
            beat_interval=beat_interval,
            avg_remaining=avg_remaining,
            min_d=min_d,
            max_d=max_d,
            base_transition=config.transition_sec,
            t=audio_t,
            beats=beats,
            is_last=(idx == n - 1),
        )

        dur = _quantize_to_frame(dur, fps, minimum=min_d)
        if trans <= 0.05:
            trans = 0.0
        else:
            trans = round(min(trans, dur * 0.38), 3)

        raw_clip_starts.append(0.0)
        raw_durations.append(dur)
        raw_transitions.append(trans)
        roles.append(role)
        energies.append(rel_energy)
        tags = [*ctx.reason_tags, mode_tag]
        reasons.append("; ".join(dict.fromkeys(tags)))

        step = max(0.1, dur - (trans if idx < n - 1 else 0.0))
        photo_elapsed += step
        audio_t += step

    # Enforce neighbor-safe transitions so ffmpeg xfade never shrinks overlaps unexpectedly
    _clamp_transitions_to_neighbors(raw_durations, raw_transitions)

    # Absorb any residual drift cleanly into hero/standard clips (keeping burst & video clips intact)
    _rebalance_durations(
        raw_durations,
        raw_transitions,
        roles,
        target_span=target_span,
        min_d=min_d,
        max_d=max_d * 1.15,
        fps=fps,
    )

    clips: list[PlannedClip] = []
    audio_cursor = 0.0
    photo_cursor = 0.0
    for idx, ctx in enumerate(contexts):
        if idx in card_indices:
            audio_cursor += card_step
        dur = raw_durations[idx]
        trans = raw_transitions[idx] if idx < n - 1 else min(config.transition_sec, dur * 0.35)
        clips.append(
            PlannedClip(
                photo=ctx.photo,
                duration_sec=dur,
                transition_after_sec=trans,
                role=roles[idx],
                reason=reasons[idx],
                start_time_sec=round(audio_cursor, 3),
                energy=round(energies[idx], 3),
                clip_start_sec=raw_clip_starts[idx],
            )
        )
        step = max(0.1, dur - (trans if idx < n - 1 else 0.0))
        audio_cursor += step
        photo_cursor += step

    # Post-rebalance zero-drift beat lock so cuts stay snapped to musical beats
    if beats:
        lock_cuts_to_beats(
            clips,
            beats,
            fps=fps,
            min_d=min_d,
            max_d=max_d * 1.25,
            card_indices=card_indices,
            card_step=card_step,
        )

    if persist_to_manifest:
        _write_plan_to_manifest(manifest, clips)

    return _summarize_plan(clips, total_span=photo_cursor)


def _build_uniform_plan(
    manifest: Manifest,
    target_span: float,
    config: VideoConfig,
    *,
    persist_to_manifest: bool,
) -> PacingPlan:
    photos = [p for p in manifest.photos if p.selected_for_video]
    if not photos:
        raise ValueError("No photos marked with selected_for_video=True in manifest.")

    fps = max(1, config.fps)
    video_plans: dict[int, tuple[float, float, float, str]] = {}
    video_span = 0.0
    photo_indices: list[int] = []
    for idx, rec in enumerate(photos):
        if rec.is_video:
            clip_start, v_dur, v_trans, v_reason = _plan_video_clip_window(
                rec, config, fps=fps, t=0.0, beats=[]
            )
            video_plans[idx] = (clip_start, v_dur, v_trans, v_reason)
            video_span += max(0.1, v_dur - (v_trans if idx < len(photos) - 1 else 0.0))
        else:
            photo_indices.append(idx)

    n = len(photos)
    n_photos = len(photo_indices)
    if config.seconds_per_photo is not None:
        photo_dur = config.seconds_per_photo
    elif n_photos > 0:
        overlap = max(0, n_photos - 1) * config.transition_sec
        rem_span = max(0.5, target_span - video_span)
        photo_dur = max(2.5, (rem_span + overlap) / n_photos)
    else:
        photo_dur = 2.5

    clips: list[PlannedClip] = []
    cursor = 0.0
    for idx, rec in enumerate(photos):
        if idx in video_plans:
            clip_start, v_dur, v_trans, v_reason = video_plans[idx]
            clips.append(
                PlannedClip(
                    photo=rec,
                    duration_sec=round(v_dur, 3),
                    transition_after_sec=round(v_trans, 3),
                    role="video",
                    reason=v_reason,
                    start_time_sec=round(cursor, 3),
                    clip_start_sec=clip_start,
                )
            )
            cursor += max(0.1, v_dur - (v_trans if idx < n - 1 else 0.0))
            continue

        trans = min(config.transition_sec, photo_dur * 0.4)
        clips.append(
            PlannedClip(
                photo=rec,
                duration_sec=round(photo_dur, 3),
                transition_after_sec=round(trans, 3),
                role="standard",
                reason="uniform pacing",
                start_time_sec=round(cursor, 3),
            )
        )
        cursor += max(0.1, photo_dur - (trans if idx < n - 1 else 0.0))

    if persist_to_manifest:
        _write_plan_to_manifest(manifest, clips)
    return _summarize_plan(clips, total_span=cursor)


def _choose_dynamic_photo_pool(
    manifest: Manifest,
    target_span: float,
    config: VideoConfig,
    *,
    timeline: AudioTimeline | None,
) -> list[PhotoRecord]:
    selected = [p for p in manifest.photos if p.selected_for_video]
    curated_photos = [p for p in manifest.photos if not p.is_video and p.selected_for_mosaic]
    selected_videos = [p for p in manifest.photos if p.is_video and p.selected_for_video]
    if not selected:
        selected = [*curated_photos, *selected_videos]
        selected.sort(key=lambda r: (r.timestamp or "9999", r.path))

    curated_total = len(curated_photos) + len(selected_videos)
    if not config.dynamic_fill_from_curated or curated_total <= len(selected):
        return _inject_burst_sequences(manifest, selected, target_span, config)

    # Subtract estimated short-video runtime so we don't over-pack photos
    est_video_span = sum(
        min(p.source_duration_sec or config.max_video_clip_sec, config.max_video_clip_sec)
        for p in selected_videos
    )
    photo_target_span = max(2.0, target_span - est_video_span)

    # Estimate natural average clip duration from target_avg_clip_sec & audio energy
    mean_energy = (
        sum(timeline.energy) / len(timeline.energy) if (timeline and timeline.energy) else 0.55
    )
    desired_avg = max(
        config.min_clip_sec + 0.15,
        min(
            config.max_clip_sec * 0.8,
            config.target_avg_clip_sec * (1.12 - 0.25 * mean_energy),
        ),
    )
    needed_photos = round(photo_target_span / desired_avg)
    needed_count = needed_photos + len(selected_videos)
    if needed_count <= len(selected):
        return _inject_burst_sequences(manifest, selected, target_span, config)

    target_count = min(curated_total, max(len(selected), needed_count))
    expanded = select_video_photos(manifest, target_count)
    return _inject_burst_sequences(manifest, expanded, target_span, config)


def _inject_burst_sequences(
    manifest: Manifest,
    base_photos: list[PhotoRecord],
    target_span: float,
    config: VideoConfig,
) -> list[PhotoRecord]:
    """Pull up to 2-3 companion frames from burst groups for rapid flipbook cuts."""
    if target_span < 12.0 or config.min_clip_sec > 0.5:
        return base_photos

    by_burst: dict[int, list[PhotoRecord]] = {}
    for rec in manifest.photos:
        if rec.burst_group_id is not None:
            by_burst.setdefault(rec.burst_group_id, []).append(rec)

    selected_paths = {p.path for p in base_photos}
    extra_budget = max(0, min(48, round(target_span / 5.0)))
    added: list[PhotoRecord] = []

    for rec in base_photos:
        if rec.burst_group_id is None or extra_budget <= 0:
            continue
        siblings = [
            s
            for s in by_burst.get(rec.burst_group_id, ())
            if s.path not in selected_paths and s.sharpness >= rec.sharpness * 0.65
        ]
        # Keep up to 2 companion frames per burst so flashes stay punchy (~0.6-0.9s per group)
        for sib in siblings[:2]:
            if extra_budget <= 0:
                break
            selected_paths.add(sib.path)
            added.append(sib)
            extra_budget -= 1

    if not added:
        return base_photos

    combined = [p for p in manifest.photos if p.path in selected_paths]
    combined.sort(key=lambda r: (r.timestamp or "9999", r.path))
    return combined


def _score_photo_contexts(
    manifest: Manifest,
    photos: list[PhotoRecord],
    *,
    title_card_mode: str = "year",
) -> list[_PhotoContext]:
    sharp_values = sorted(p.sharpness for p in photos)
    n = len(photos)

    # Identify anchor bounds matching the active grouping (year vs chapter)
    anchor_paths: set[str] = set()
    if n > 0:
        anchor_paths.add(photos[0].path)
        anchor_paths.add(photos[-1].path)

    if title_card_mode == "year":
        by_year: dict[int | None, list[str]] = {}
        for p in photos:
            yr = p.parsed_timestamp.year if p.parsed_timestamp else None
            by_year.setdefault(yr, []).append(p.path)
        for paths in by_year.values():
            anchor_paths.add(paths[0])
            anchor_paths.add(paths[-1])
    elif title_card_mode == "chapter":
        by_trip: dict[int, list[str]] = {}
        for p in photos:
            if p.trip_index is not None:
                by_trip.setdefault(p.trip_index, []).append(p.path)
        for paths in by_trip.values():
            anchor_paths.add(paths[0])
            anchor_paths.add(paths[-1])

    burst_counts: dict[int, int] = {}
    for p in photos:
        if p.burst_group_id is not None:
            burst_counts[p.burst_group_id] = burst_counts.get(p.burst_group_id, 0) + 1

    contexts: list[_PhotoContext] = []
    for idx, rec in enumerate(photos):
        tags: list[str] = []
        sharp_rank = bisect.bisect_right(sharp_values, rec.sharpness) / max(1, len(sharp_values))

        is_anchor = rec.path in anchor_paths
        dt_nearest_min = _nearest_neighbor_minutes(photos, idx)
        is_isolated = dt_nearest_min is not None and dt_nearest_min >= 180.0
        is_dense = dt_nearest_min is not None and dt_nearest_min <= 12.0

        is_burst = rec.burst_group_id is not None and burst_counts.get(rec.burst_group_id, 0) >= 2

        novelty = 0.5
        if idx > 0 and rec.dhash and photos[idx - 1].dhash:
            novelty = hamming_distance(rec.dhash, photos[idx - 1].dhash) / 64.0

        score = 0.35 * sharp_rank + 0.12 * (0.0 if rec.is_portrait else 1.0) + 0.13 * novelty
        if is_anchor:
            score += 0.25
            tags.append("year anchor" if title_card_mode == "year" else "chapter anchor")
        if is_isolated:
            score += 0.18
            tags.append("unique moment")
        if is_dense:
            score -= 0.16
            tags.append("dense sequence")
        if sharp_rank >= 0.75:
            tags.append("sharp shot")
        if not rec.is_portrait:
            tags.append("16:9 friendly")
        if is_burst:
            score -= 0.22
            tags.append("kinetic burst")

        importance = max(0.0, min(1.0, score))
        contexts.append(
            _PhotoContext(
                photo=rec,
                importance=importance,
                is_anchor=is_anchor,
                is_isolated=is_isolated,
                is_dense=is_dense,
                sharpness_pct=sharp_rank,
                is_burst_member=is_burst,
                reason_tags=tags or ["balanced moment"],
            )
        )
    return contexts


def _assign_slot(
    ctx: _PhotoContext,
    *,
    energy: float,
    beat_density: float,
    beat_interval: float | None,
    avg_remaining: float,
    min_d: float,
    max_d: float,
    base_transition: float,
    t: float,
    beats: list[float],
    is_last: bool,
) -> tuple[str, float, float, str]:
    # Burst micro-sequences always play as rapid kinetic cuts locked to 1 beat when available
    if ctx.is_burst_member:
        target = min(0.42, max(min_d, beat_interval or (min_d + 0.12 * (1.0 - energy))))
        dur = _snap_to_beat(t, target, beats, min_d=min_d, max_d=0.48)
        return "burst", dur, 0.0, "kinetic burst cut"

    # Fast tempo / high-energy drop -> cut on every 1 beat (snappy hard cuts!)
    is_fast_tempo = beat_interval is not None and beat_interval <= 0.48
    is_slow_tempo = beat_interval is None or beat_interval >= 0.80
    if (
        (energy >= 0.58 or beat_density >= 2.1 or (is_fast_tempo and energy >= 0.42))
        and not ctx.is_anchor
        and ctx.importance < 0.72
    ):
        if beat_interval is not None:
            # 1 beat if >= min_d, else 2 beats so cuts stay readable and locked to the beat grid
            beat_target = beat_interval if beat_interval >= min_d else beat_interval * 2.0
            target = min(0.54, max(min_d, beat_target))
        else:
            target = min(0.48, max(min_d, 0.44 - 0.22 * max(0.0, energy - 0.55) / 0.45))
        dur = _snap_to_beat(t, target, beats, min_d=min_d, max_d=0.58)
        return "burst", dur, 0.0, f"beat drop ({energy:.2f})"

    # Slow tempo, quiet vocal builds, or section anchors -> expressive 2-4 beat hero holds
    if (
        (ctx.is_anchor and energy < 0.75)
        or (ctx.importance >= 0.70 and energy < 0.52)
        or energy < 0.28
        or (is_slow_tempo and energy < 0.50)
    ):
        if beat_interval is not None:
            # Hold 2-4 beats proportional to tempo & remaining photo budget
            desired_beats = max(2, min(4, round(max(1.5, avg_remaining * 1.35) / beat_interval)))
            base = max(1.35, min(max_d, desired_beats * beat_interval))
        else:
            base = max(
                1.45,
                min(max_d, avg_remaining * 1.45 + 0.65 * ctx.importance - 0.35 * energy),
            )
        trans = min(base_transition, base * 0.35)
        dur = _snap_to_beat(t, base, beats, min_d=1.25, max_d=max_d, transition_sec=trans)
        trans = min(base_transition, dur * 0.35)
        return "hero", dur, trans, f"hero hold (energy {energy:.2f})"

    # Standard music-paced shot -> follows local tempo directly (1-3 beats)
    if beat_interval is not None:
        raw_target = max(
            0.45, min(max_d, avg_remaining * (1.15 - 0.50 * energy) + 0.20 * ctx.importance)
        )
        n_beats = max(1, min(4, round(raw_target / beat_interval)))
        base = max(min_d, min(max_d, n_beats * beat_interval))
    else:
        base = max(0.55, min(1.55, avg_remaining * (1.15 - 0.50 * energy) + 0.25 * ctx.importance))

    est_trans = 0.0 if (energy >= 0.44 or base < 0.90) else min(base_transition * 0.55, base * 0.28)
    dur = _snap_to_beat(
        t,
        base,
        beats,
        min_d=max(min_d, 0.42),
        max_d=min(max_d, 1.85),
        transition_sec=est_trans,
    )
    if energy >= 0.44 or dur < 0.85:
        trans = 0.0
    else:
        trans = min(base_transition * 0.55, dur * 0.28)
    return "standard", dur, trans, f"beat-paced (energy {energy:.2f})"


def _clamp_transitions_to_neighbors(
    durations: list[float],
    transitions: list[float],
) -> None:
    """Ensure every transition fits both adjacent clips (hard-cutting into/out of rapid flashes)."""
    n = len(durations)
    for i in range(n - 1):
        if transitions[i] <= 0.05 or durations[i] < 0.55 or durations[i + 1] < 0.55:
            transitions[i] = 0.0
        else:
            clamped = round(min(transitions[i], durations[i] * 0.38, durations[i + 1] * 0.38), 3)
            transitions[i] = 0.0 if clamped <= 0.05 else clamped


def _rebalance_durations(
    durations: list[float],
    transitions: list[float],
    roles: list[str],
    *,
    target_span: float,
    min_d: float,
    max_d: float,
    fps: int,
) -> None:
    n = len(durations)
    _clamp_transitions_to_neighbors(durations, transitions)
    current = sum(durations) - sum(transitions[:-1]) if n > 1 else sum(durations)
    diff = target_span - current
    if abs(diff) <= 0.08:
        return

    # Adjust hero clips first, spilling over into standard (and finally all) if saturated
    tiers: tuple[tuple[str, ...], ...] = (
        ("hero",),
        ("standard",),
        ("hero", "standard"),
        ("burst",),
    )
    for tier_roles in tiers:
        if abs(diff) <= 0.05:
            break
        adjustable = [i for i, r in enumerate(roles) if r in tier_roles]
        for _ in range(4):
            if abs(diff) <= 0.05 or not adjustable:
                break
            delta = diff / len(adjustable)
            next_adj: list[int] = []
            for idx in adjustable:
                floor = min_d if roles[idx] != "hero" else max(1.0, min_d)
                ceil = max_d if roles[idx] != "burst" else max(0.65, min(max_d, 1.2))
                proposed = _quantize_to_frame(
                    max(floor, min(ceil, durations[idx] + delta)), fps, minimum=floor
                )
                if proposed != durations[idx]:
                    durations[idx] = proposed
                    if floor < proposed < ceil:
                        next_adj.append(idx)
            _clamp_transitions_to_neighbors(durations, transitions)
            current = sum(durations) - sum(transitions[:-1]) if n > 1 else sum(durations)
            diff = target_span - current
            adjustable = next_adj


def _sample_energy(
    timeline: AudioTimeline | None,
    t: float,
    progress: float,
) -> float:
    if timeline is None or not timeline.energy:
        # Smooth dramatic arc when rendering without audio analysis
        if progress < 0.20:
            return 0.30 + progress * 1.5
        if progress < 0.78:
            return 0.60 + 0.30 * abs((progress * 4.0) % 2.0 - 1.0)
        return max(0.25, 0.80 - (progress - 0.78) * 2.5)

    step = max(0.01, timeline.step_sec)
    center = int(round(t / step))
    radius = max(1, round(0.6 / step))
    lo = max(0, center - radius)
    hi = min(len(timeline.energy), center + radius + 1)
    if lo >= hi:
        return timeline.energy[-1]
    return float(sum(timeline.energy[lo:hi]) / (hi - lo))


def _snap_to_beat(
    t: float,
    target_dur: float,
    beats: list[float],
    *,
    min_d: float,
    max_d: float,
    transition_sec: float = 0.0,
) -> float:
    """Snap clip duration so its visual cut (or crossfade midpoint) lands directly on a beat."""
    if not beats:
        return max(min_d, min(max_d, target_dur))
    half_tr = transition_sec * 0.5 if transition_sec > 0.05 else 0.0
    desired_visual_cut = t + target_dur - half_tr
    lo_idx = bisect.bisect_left(beats, t + min_d - half_tr)
    hi_idx = bisect.bisect_right(beats, t + max_d - half_tr)
    if lo_idx >= hi_idx:
        return max(min_d, min(max_d, target_dur))

    best_beat = min(beats[lo_idx:hi_idx], key=lambda b: abs(b - desired_visual_cut))
    if abs(best_beat - desired_visual_cut) <= max(0.32, target_dur * 0.45):
        return max(min_d, min(max_d, (best_beat - t) + half_tr))
    return max(min_d, min(max_d, target_dur))


def _local_beat_interval(
    beats: list[float],
    t: float,
    window_sec: float = 4.0,
) -> float | None:
    """Estimate the local median inter-beat interval (seconds/beat) around timestamp `t`."""
    if len(beats) < 2:
        return None
    half = window_sec * 0.5
    lo = bisect.bisect_left(beats, t - half)
    hi = bisect.bisect_right(beats, t + half)
    local = beats[lo:hi]
    if len(local) < 3:
        return None
    gaps = sorted(b - a for a, b in zip(local, local[1:], strict=False) if b > a)
    if not gaps:
        return None
    return gaps[len(gaps) // 2]


def _title_card_start_indices(photos: list[PhotoRecord], *, mode: str) -> set[int]:
    """Return photo indices that are immediately preceded by a section title card."""
    if not photos or mode == "none":
        return set()
    starts: set[int] = set()
    if mode == "year":
        prev_year: int | None = None
        for idx, rec in enumerate(photos):
            yr = rec.parsed_timestamp.year if rec.parsed_timestamp else None
            if idx == 0 or yr != prev_year:
                if yr is not None:
                    starts.add(idx)
            prev_year = yr
        return starts
    # Chapter mode: a title card precedes index 0 and every trip_index boundary
    prev_trip: int | None = None
    for idx, rec in enumerate(photos):
        if idx == 0 or rec.trip_index != prev_trip:
            starts.add(idx)
        prev_trip = rec.trip_index
    return starts


def lock_cuts_to_beats(
    clips: list[PlannedClip],
    beats: list[float],
    *,
    fps: int,
    min_d: float,
    max_d: float,
    card_indices: set[int] | None = None,
    card_step: float = 0.0,
) -> None:
    """Nudge inter-clip cut boundaries onto exact beats without changing total duration."""
    if not beats or len(clips) < 2:
        return
    cards = card_indices or set()
    n = len(clips)

    def _clip_floor(i: int) -> float:
        prev_tr = clips[i - 1].transition_after_sec if (i > 0 and i not in cards) else 0.0
        curr_tr = clips[i].transition_after_sec if i < n - 1 else 0.0
        has_tr = prev_tr > 0.05 or curr_tr > 0.05
        return max(
            min_d,
            0.55 if has_tr else min_d,
            (prev_tr / 0.40) if prev_tr > 0.05 else min_d,
            (curr_tr / 0.40) if curr_tr > 0.05 else min_d,
        )

    t_curr = 0.0
    for idx in range(n):
        if idx in cards:
            t_curr += card_step
        clips[idx].start_time_sec = round(t_curr, 3)

        if idx < n - 1 and (idx + 1) not in cards and clips[idx].role != "video":
            a = clips[idx]
            half_tr = a.transition_after_sec * 0.5 if a.transition_after_sec > 0.05 else 0.0
            t_visual = t_curr + a.duration_sec - half_tr

            pos = bisect.bisect_left(beats, t_visual)
            candidates: list[float] = []
            if pos > 0:
                candidates.append(beats[pos - 1])
            if pos < len(beats):
                candidates.append(beats[pos])
            candidates.sort(key=lambda bt: abs(bt - t_visual))

            floor_a = _clip_floor(idx)
            applied = False
            for beat in candidates:
                raw_shift = beat - t_visual
                if abs(raw_shift) > 0.55:
                    continue
                shift = round(raw_shift * fps) / float(fps)
                if shift == 0.0:
                    applied = True
                    break
                new_a = round(a.duration_sec + shift, 4)
                if not (floor_a <= new_a <= max_d):
                    continue
                # Absorb `-shift` in the nearest following non-video clip in the same section
                for j in range(idx + 1, min(n, idx + 5)):
                    if j in cards:
                        break
                    if clips[j].role == "video":
                        continue
                    new_j = round(clips[j].duration_sec - shift, 4)
                    if _clip_floor(j) <= new_j <= max_d:
                        a.duration_sec = new_a
                        clips[j].duration_sec = new_j
                        a.photo.duration_sec = round(new_a, 3)
                        clips[j].photo.duration_sec = round(new_j, 3)
                        applied = True
                        break
                if applied:
                    break

        t_curr += max(
            0.1,
            clips[idx].duration_sec - (clips[idx].transition_after_sec if idx < n - 1 else 0.0),
        )


def _nearest_neighbor_minutes(photos: list[PhotoRecord], idx: int) -> float | None:
    curr = photos[idx].parsed_timestamp
    if curr is None:
        return None
    gaps: list[float] = []
    for neighbor_idx in (idx - 1, idx + 1):
        if 0 <= neighbor_idx < len(photos):
            dt = photos[neighbor_idx].parsed_timestamp
            if dt is not None:
                gaps.append(abs((curr - dt).total_seconds()) / 60.0)
    return min(gaps) if gaps else None


def _quantize_to_frame(duration_sec: float, fps: int, *, minimum: float) -> float:
    frames = max(max(2, round(minimum * fps)), round(duration_sec * fps))
    return round(frames / float(fps), 4)


def _energy_bounds(timeline: AudioTimeline | None) -> tuple[float, float]:
    if timeline is None or len(timeline.energy) < 5:
        return 0.0, 1.0
    vals = sorted(timeline.energy)
    lo = vals[max(0, int(len(vals) * 0.10))]
    hi = vals[min(len(vals) - 1, int(len(vals) * 0.92))]
    if hi - lo < 0.10:
        return 0.0, 1.0
    return lo, hi


def _normalize_energy(raw_energy: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (raw_energy - lo) / max(0.10, hi - lo)))


def _local_beat_density(beats: list[float], t: float, window_sec: float = 3.0) -> float:
    if not beats:
        return 0.0
    half = window_sec * 0.5
    lo = bisect.bisect_left(beats, t - half)
    hi = bisect.bisect_right(beats, t + half)
    return (hi - lo) / window_sec


def _plan_video_clip_window(
    rec: PhotoRecord,
    config: VideoConfig,
    *,
    fps: int,
    t: float,
    beats: list[float],
) -> tuple[float, float, float, str]:
    """Compute (clip_start_sec, duration_sec, transition_sec, reason) for a short video clip."""
    src_dur = float(rec.source_duration_sec or 0.0)
    has_custom = rec.clip_start_sec is not None or rec.clip_end_sec is not None

    if has_custom:
        win_start = max(0.0, float(rec.clip_start_sec or 0.0))
        if rec.clip_end_sec is not None:
            win_end = (
                min(src_dur, float(rec.clip_end_sec)) if src_dur > 0 else float(rec.clip_end_sec)
            )
        else:
            win_end = src_dur
        avail = max(0.2, win_end - win_start)
        dur = _quantize_floor_to_frame(avail, fps)
        reason = f"video clip (custom trim {win_start:.1f}s–{win_start + dur:.1f}s)"
    else:
        max_v = max(0.2, config.max_video_clip_sec)
        min_v = min(max_v, max(0.2, config.min_video_clip_sec))
        if src_dur <= max_v + 0.05:
            win_start = 0.0
            dur = _quantize_floor_to_frame(max(0.2, src_dur), fps)
            reason = "video clip"
        else:
            target_dur = (
                _snap_to_beat(t, max_v, beats, min_d=min_v, max_d=max_v) if beats else max_v
            )
            dur = min(src_dur, _quantize_floor_to_frame(target_dur, fps))
            win_start = round(max(0.0, (src_dur - dur) / 2.0), 3)
            reason = f"video clip (auto-trimmed {src_dur:.1f}s->{dur:.1f}s)"

    trans = round(min(config.transition_sec, dur * 0.35), 3)
    if trans <= 0.05:
        trans = 0.0
    return round(win_start, 3), dur, trans, reason


def _quantize_floor_to_frame(duration_sec: float, fps: int) -> float:
    frames = max(2, int(duration_sec * fps))
    return round(frames / float(fps), 4)


def _write_plan_to_manifest(manifest: Manifest, clips: list[PlannedClip]) -> None:
    by_path = {c.photo.path: c for c in clips}
    for rec in manifest.photos:
        planned = by_path.get(rec.path)
        if planned is None:
            rec.selected_for_video = False
            rec.video_role = None
            rec.duration_sec = None
            rec.transition_sec = None
            rec.pacing_reason = None
            rec.audio_energy = None
        else:
            rec.selected_for_video = True
            rec.video_role = planned.role
            rec.duration_sec = round(planned.duration_sec, 3)
            rec.transition_sec = round(planned.transition_after_sec, 3)
            rec.pacing_reason = planned.reason
            rec.audio_energy = round(planned.energy, 3)
            if rec.is_video:
                rec.clip_start_sec = round(planned.clip_start_sec, 3)


def _summarize_plan(clips: list[PlannedClip], *, total_span: float) -> PacingPlan:
    durs = [c.duration_sec for c in clips]
    return PacingPlan(
        clips=clips,
        total_photo_span_sec=round(total_span, 2),
        burst_count=sum(1 for c in clips if c.role == "burst"),
        standard_count=sum(1 for c in clips if c.role == "standard"),
        hero_count=sum(1 for c in clips if c.role == "hero"),
        video_count=sum(1 for c in clips if c.role == "video"),
        min_clip_sec=round(min(durs), 3) if durs else 0.0,
        max_clip_sec=round(max(durs), 3) if durs else 0.0,
        avg_clip_sec=round(sum(durs) / len(durs), 3) if durs else 0.0,
    )
