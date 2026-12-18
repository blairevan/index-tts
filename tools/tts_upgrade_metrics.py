"""Measure playback, forced alignment and connect selection from existing CLI evidence."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from array import array
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .validate_tts_upgrade import Job

EXTENSIONS = ("mp3", "srt", "json")


def near(actual: float, target: float, label: str, tolerance: float = 0.002) -> None:
    """Allow for independent millisecond rounding of diagnostic timestamps."""
    if not math.isfinite(actual) or not math.isclose(actual, target, abs_tol=tolerance):
        raise ValueError(f"{label}: measured {actual:.6g}, expected {target:.6g}")


def timing_rows(log: str, token: str) -> list[dict[str, str]]:
    """Parse only CLI timing markers, ignoring tqdm and model diagnostics."""
    return [
        dict(re.findall(r"(\w+)=([^\s]+)", line))
        for line in log.splitlines()
        if "[timing-debug] " + token in line
    ]


def verify_metrics(job: Job, result: dict, log: str, record: dict) -> None:
    """Compare raw model samples, final subtitles and actual alignment evidence."""
    actions = timing_rows(log, "generated_action=")
    before = timing_rows(log, "output_before_padding")
    after = timing_rows(log, "output_after_padding")
    units = [
        int(row["subtitle_units"])
        for row in timing_rows(log, "coherent_group=")
        if "subtitle_units" in row
    ]
    replacements = result.get("regeneration_groups", [])
    if "retained_audio" in result:
        record["retained_audio"] = result["retained_audio"]
    if job.edits:
        multi = sum(len(g["sentence_ids"]) > 1 for g in replacements)
        aligned = sum(g["timing_method"] == "whisperx_alignment" for g in replacements)
        failed = sum(
            g["timing_method"] == "pronunciation_weight_fallback" for g in replacements
        )
    else:
        multi = sum(n > 1 for n in units)
        aligned = len(
            re.findall(
                r"WhisperX aligned coherent group \d+ with [1-9]\d* characters", log
            )
        )
        failed = log.count("WhisperX alignment fallback for group ")
    record["alignment"] = dict(
        multi=multi, aligned=aligned, failed=failed, weighted=multi - aligned
    )
    timings = record["timing"] = []
    pause = 0.8 if job.name.startswith("A02") else 0.0
    size = len(job.edits) or 1
    if (
        len(actions) != size + int(bool(pause))
        or len(before) != size
        or len(after) != size
    ):
        raise ValueError("Incomplete action or padding diagnostics")
    durations = [int(a["samples"]) / int(a["sample_rate"]) for a in actions]
    for i, (pre, post) in enumerate(zip(before, after)):
        raw = durations[i] if job.edits else sum(durations) + pause
        stretched = float(pre["audio_duration"])
        # Local CLI passes need_timestamps=False, leaving debug duration unscaled.
        if job.edits:
            stretched = replacements[i]["generated_samples"] / result["sample_rate"]
        padded = float(post["audio_duration"])
        speed = raw / stretched
        expected = (
            job.edits[i][2]
            if job.edits
            else {"A05_slow": 0.8, "A05_fast": 1.2}.get(job.name, 1.0)
        )
        silence = 0.0 if job.edits or job.name == "A05_fast" else 0.3
        timing = dict(
            speed=round(speed, 6),
            expected_speed=expected,
            generated_seconds=raw,
            stretched_seconds=stretched,
            added_silence_seconds=round(padded - float(pre["audio_duration"]), 4),
        )
        timings.append(timing)
        near(stretched, raw / expected, "Playback speed")
        for marker in (pre, post):
            for field in ("leading_silence", "trailing_silence"):
                near(float(marker[field]), silence, field)
        near(timing["added_silence_seconds"], 2 * silence, "Added silence")
        if job.edits:
            continue
        rows = result["sentences"]
        near(result["total_seconds"], padded, "Padded duration", 0.006)
        near(float(post["first_subtitle_start"]), rows[0]["start"], "First cue")
        near(float(post["last_subtitle_end"]), rows[-1]["end"], "Last cue")
        near(
            rows[0]["start"] - float(pre["first_subtitle_start"]),
            silence,
            "Leading silence",
        )
        offset = float(pre["last_subtitle_end"]) + silence - rows[-1]["end"]
        timing.update(offset_seconds=round(offset, 4), pause_seconds=pause)
        near(
            offset,
            0.05 if job.name == "A05_slow" else float(actions[0]["active_start"]),
            "Subtitle offset",
        )
        if sum(units) != len(rows):
            raise ValueError("Inconsistent group/cue counts")
        if job.name.startswith(("A01", "A05")):
            if not multi:
                raise ValueError("No multi-sentence alignment exercised")
            validate_boundaries(log, rows, stretched / raw, silence, offset)
    if aligned != multi or failed:
        raise ValueError("Incomplete WhisperX multi-sentence alignment")


def validate_boundaries(
    log: str, rows: list[dict], scale: float, silence: float, offset: float
) -> None:
    """Verify every logged start and end through speed, padding and offset."""
    groups = timing_rows(log, "coherent_group=")
    raw = {g["coherent_group"]: g for g in groups if "raw_first_start" in g}
    index = 0
    for group in groups:
        if "subtitle_units" not in group:
            continue
        count = int(group["subtitle_units"])
        if count > 1:
            bounds = raw.get(group["coherent_group"])
            if not bounds:
                raise ValueError("Missing measured WhisperX boundaries")
            pairs = [(index, "raw_first"), (index + count - 1, "raw_last")]
        else:
            bounds = group
            pairs = [(index, "model")]
        for pos, prefix in pairs:
            for key in ("start", "end"):
                shift = 0 if pos == 0 and key == "start" else offset
                expected = float(bounds[f"{prefix}_{key}"]) * scale + silence - shift
                near(rows[pos][key], expected, f"Cue {pos + 1} {key}", 0.003)
        index += count


def check_winner(selection: dict) -> dict:
    """Recompute internal character gap scores and verify the best accepted version."""
    accepted = [c for c in selection["candidates"] if c["accepted"]]
    if not accepted:
        raise ValueError("No accepted connect candidate")
    winner = min(accepted, key=lambda row: row["score"])
    if (winner["candidateIndex"], winner["version"]) != (
        selection["selectedCandidateIndex"],
        selection["selectedVersion"],
    ):
        raise ValueError("Wrong connect candidate selected")
    gaps = winner["gaps"]
    pairs = [
        (a, b)
        for span in selection["connectSpans"]
        for a, b in zip(span["text"], span["text"][1:])
    ]
    if not gaps or pairs != [(g["leftText"], g["rightText"]) for g in gaps]:
        raise ValueError("Missing or unexpected connect boundaries")
    near(selection["speechSpeed"], 1.0, "Connect speed")
    for gap in gaps:
        near(
            gap["perceivedGapMs"],
            gap["rawGapMs"] / selection["speechSpeed"],
            "Character gap",
        )
    values = [gap["perceivedGapMs"] for gap in gaps]
    near(winner["score"][2], max(values), "Maximum gap")
    near(winner["score"][3], sum(values), "Total gap")
    return {k: winner[k] for k in ("candidateIndex", "version", "score", "gaps")}


def stamp(seconds: float, sep: str = ".") -> str:
    """Round once to milliseconds for both SRT and replacement intervals."""
    minutes, ms = divmod(round(seconds * 1000), 60000)
    return f"{minutes // 60:02}:{minutes % 60:02}:{ms // 1000:02}{sep}{ms % 1000:03}"


def validate_cues(rows: list[dict], srt: str, seconds: float) -> None:
    """Require matching cue text, ordinal and millisecond times within audio."""
    blocks = re.split(r"\n\s*\n", srt.strip())
    if not rows or len(rows) != len(blocks):
        raise ValueError("JSON/SRT cue count mismatch")
    previous = 0
    for n, (row, block) in enumerate(zip(rows, blocks), 1):
        start, end, text = row["start"], row["end"], row["text"]
        if not previous <= start < end <= seconds + 0.01:
            raise ValueError(f"Invalid time range at cue {n}")
        if (
            not isinstance(text, str)
            or not text.strip()
            or re.search(r"[\[\]\x01|]", text)
        ):
            raise ValueError(f"Empty cue or markup leak at cue {n}")
        expected = f"{n}\n{stamp(start, ',')} --> {stamp(end, ',')}\n{text}"
        if block.strip() != expected.strip():
            raise ValueError(f"SRT differs from JSON at cue {n}")
        previous = end


def validate_edit(job: Job, source: dict, result: dict) -> None:
    """Rebuild and verify splice offsets in samples."""
    rows, old = result["sentences"], source["sentences"]
    groups, rate = result["regeneration_groups"], result["sample_rate"]
    if (
        len(groups) != len(job.edits)
        or len(rows) != len(old)
        or rate != source["sample_rate"]
    ):
        raise ValueError("Regeneration changed cue count, group count or sample rate")
    edits, shifts = {}, {}
    cursor = shift = last_right = 0
    for group, (i, text, _) in zip(groups, job.edits):
        items = text if isinstance(text, list) else [text]
        stop = i + len(items)
        if group["sentence_ids"] != list(range(i + 1, stop + 1)):
            raise ValueError("Replacement covered unexpected cues")
        # Reflect the CLI request's millisecond precision, even for sub-ms source JSON.
        start = round(round(old[i]["start"] * 1000) / 1000 * rate)
        end = round(round(old[stop - 1]["end"] * 1000) / 1000 * rate)
        left, right = group["left_overlap_samples"], group["right_overlap_samples"]
        frames = group["generated_samples"]
        if (
            not all(type(v) is int for v in (left, right, frames))
            or min(left, right) < 0
            or max(left, right) > round(0.015 * rate)
            or frames <= left + right
        ):
            raise ValueError("Invalid replacement sample or overlap count")
        # Adjacent edits share one crossfade, charged to the preceding group.
        shared = start == cursor
        if (shared and left != last_right) or (
            not shared and start - cursor < last_right + left
        ):
            raise ValueError("Inconsistent overlap between replacements")
        delta = frames - (end - start) - right - (0 if shared else left)
        if group["delta_samples"] != delta:
            raise ValueError(
                f"Wrong replacement delta at cue {i + 1}: expected {delta}"
            )
        boundary = (start + shift + (left if shared else 0)) / rate
        for row in rows[i:stop]:
            near(row["start"], boundary, "Replacement start", 0.00051)
            if not row["end"] > row["start"]:
                raise ValueError("Replacement cue has no duration")
            boundary = row["end"]
        shift += delta
        near(boundary, (end + shift) / rate, "Replacement end", 0.00051)
        edits.update(enumerate(items, i))
        shifts[stop] = delta / rate
        cursor, last_right = end, right
    near(
        result["total_seconds"] - source["total_seconds"],
        shift / rate,
        "Track duration after edit",
        0.0101,
    )
    offset = 0
    for i, (a, b) in enumerate(zip(old, rows)):
        offset += shifts.get(i, 0)
        if b["text"] != edits.get(i, a["text"]):
            raise ValueError(f"Unexpected text at cue {i + 1}")
        if i not in edits and any(
            abs(b[k] - a[k] - offset) > 0.0011 for k in ("start", "end")
        ):
            raise ValueError(f"Time drift at retained cue {i + 1}")


def decode_pcm(path: str) -> array:
    """Decode mono, gapless, native-rate signed 16-bit samples for comparison."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", path]
    samples = array(
        "h", subprocess.check_output(command + ["-ac", "1", "-f", "s16le", "-"])
    )
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def validate_failure(folder: Path, code: int, expected: str, log: str) -> None:
    """Accept only the requested failure, without publishing any fresh artifact."""
    if code <= 0 or expected not in log:
        raise ValueError(f"Expected rejection: {expected}, got exit {code}")
    for ext in EXTENSIONS:
        if ext == "mp3" and folder.name == "A09_collision":
            continue
        if (folder / f"audio.{ext}").exists():
            raise ValueError(f"Failed case published {ext}")


def validate_output(folder: Path, job: Job, source: dict) -> dict:
    """Independently probe and decode audio, compare subtitles and connect evidence."""
    path = str(folder / "audio.mp3")
    probe_args = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries"]
    probe_args += ["stream=codec_name,sample_rate:format=duration", "-of", "json", path]
    probe = json.loads(subprocess.check_output(probe_args))
    stream = probe["streams"][0]
    seconds = float(probe["format"]["duration"])
    result = json.loads((folder / "audio.json").read_text())
    if (
        stream["codec_name"] != "mp3"
        or int(stream["sample_rate"]) != result["sample_rate"]
        or result["audio_file"] != "audio.mp3"
    ):
        raise ValueError("MP3 metadata disagrees with JSON")
    # MP3 containers include encoder delay and frame padding.
    if (
        not math.isfinite(seconds)
        or seconds <= 0
        or not math.isclose(result["total_seconds"], seconds, abs_tol=0.15)
    ):
        raise ValueError("Invalid MP3 duration or JSON duration mismatch")
    pcm = decode_pcm(path)
    rate = result["sample_rate"]
    near(len(pcm) / rate, result["total_seconds"], "Decoded duration", 0.01)
    if not job.edits and job.name != "A05_fast":
        # Leave two MP3 frames at each transition for codec ringing.
        window = round(rate * 0.3) - 2304
        if window <= 0 or any(pcm[:window]) or any(pcm[-window:]):
            raise ValueError("Non-silent samples inside required padding")
    rows = result["sentences"]
    validate_cues(
        rows, (folder / "audio.srt").read_text(), min(seconds, result["total_seconds"])
    )
    if job.edits:
        if __package__:
            from .tts_upgrade_splice import check_splice
        else:
            from tts_upgrade_splice import check_splice

        validate_edit(job, source, result)
        result["retained_audio"] = check_splice(
            folder.parent / "A01_voice01" / "audio.mp3",
            Path(path),
            folder / "audio_debug_segments",
            source["sentences"],
            result["regeneration_groups"],
        )
        return result
    display = re.sub(r"\[connect:([^\]]+)\]", r"\1", job.text)
    if job.name.startswith("A02"):
        display = "请行走到展示区。这里介绍傩舞。"
    if "".join(item["text"] for item in rows) != display:
        raise ValueError("Display text differs from manuscript")
    if job.name.startswith(("A03", "A04")):
        result["connect"] = validate_selection(folder, job)
    if job.name.startswith("A08"):
        delta = result["total_seconds"] - source["total_seconds"]
        if delta == 0 or (delta < 0) != (job.name == "A08_short"):
            raise ValueError("Did not demonstrate the requested duration change")
    return result


def validate_selection(folder: Path, job: Job) -> list[dict]:
    """Check the configured candidate count and exact effective Chinese spans."""
    expected = (
        ["课程门户首页"]
        if job.name.startswith("A03")
        else ["鲁塘", "年后", "还和", "双龙戏珠", "的传说有关"]
    )
    count = int(job.flags[1]) if job.flags else 3
    scores = []
    spans = []
    for file in sorted(folder.rglob("selection.json")):
        selection = json.loads(file.read_text())
        candidates = selection["candidates"]
        if len({c["candidateIndex"] for c in candidates}) != count:
            raise ValueError("Wrong number of connect candidates")
        scores.append(check_winner(selection))
        spans.extend(span["text"] for span in selection["connectSpans"])
    if spans != expected:
        raise ValueError(f"Wrong connect spans: {spans}")

    return scores
