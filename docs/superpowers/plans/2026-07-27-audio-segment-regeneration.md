# Audio Segment Regeneration Implementation Plan

> **Revision note (2026-08-02):** Segment speech speed was added by `2026-08-02-segment-speech-speed.md`; the examples and interfaces below are updated to the four-value contract.

> **Revision note (2026-08-02):** Generated subtitles must use independently generated WAV sample durations or reliable model/forced-alignment timestamps. Character-count time splitting is prohibited.

> **Revision note (2026-08-02):** Normal synthesis text is split into semantic subtitle units before inference and timed from real generated segment boundaries.

> **Revision note (2026-08-02):** Pre-split units are passed as forced segments to one IndexTTS inference so they share emotion context and use the model's exact segment timestamps.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `cli_v2.py` mode that replaces multiple subtitle-aligned ranges in an existing MP3 with newly synthesized speech and emits a rebuilt SRT and/or JSON subtitle timeline.

**Architecture:** Keep model-specific argument handling in `cli_v2.py` and place parsing, validation, waveform splicing, subtitle rebuilding, and safe output publication in a focused `audio_segment_regenerator.py` module. Inject the TTS segment generator and subtitle markup adapters so core behavior can be tested without initializing IndexTTS2.

**Tech Stack:** Python 3.10+, standard library, PyTorch 2.8, torchaudio 2.8, librosa through the existing speed helper, `unittest`.

## Global Constraints

- Do not add dependencies.
- Do not modify or overwrite the source MP3 or source subtitle.
- Do not overwrite an existing regeneration output.
- Do not force replacement clips to match the original range duration.
- Accept the existing SRT and JSON subtitle formats and generate either or both current output formats.
- Preserve the existing full-text `--text` mode.
- Add English docstrings and explicit types to every new function, method, and class.
- Do not create a Git commit; leave all changes in the working tree.
- Do not claim GPU tests passed locally. Prepare exact server commands and manual checks.

---

## File Structure

- Create `audio_segment_regenerator.py`: typed data models, timestamp and subtitle parsing, request validation, subtitle rebuilding, waveform normalization/splicing, output serialization, and safe publication.
- Modify `cli_v2.py`: make `--text` conditionally required, add regeneration arguments, validate mode selection, initialize the model once, and inject existing markup/speed behavior into the regenerator.
- Create `tests/test_audio_segment_regenerator.py`: pure parsing/timeline tests plus fake-waveform orchestration tests that never initialize IndexTTS2.
- Modify `docs/README_zh.md`: CLI examples, parameter contracts, limitations, server test commands, GPU smoke command, and manual acceptance checklist.

### Task 1: Typed replacement and subtitle parsing contracts

**Files:**
- Create: `audio_segment_regenerator.py`
- Test: `tests/test_audio_segment_regenerator.py`

**Interfaces:**
- Produces: `SubtitleItem`, `ReplacementRequest`, `parse_cli_timestamp(value: str) -> float`, `parse_replacements(value: str) -> list[ReplacementRequest]`, `load_subtitles(path: str) -> list[SubtitleItem]`.
- Consumes: current SRT blocks and JSON objects with a `sentences` list containing numeric `start`, numeric `end`, and string `text`.

- [ ] **Step 1: Add failing parser tests**

Cover strict `HH:MM:SS.mmm`, the provided two-item JSON array, multiline SRT, current JSON subtitle shape, malformed JSON, wrong tuple length, empty text, and invalid subtitle entries.

```python
def test_parse_replacements_accepts_multiple_items(self) -> None:
    value = '[["00:00:04.509","00:00:06.655","第一，具有相同的度；",1.0],["00:00:19.537","00:00:21.899","结果还是 n 度关系，",1.0]]'
    requests = parse_replacements(value)
    self.assertEqual(2, len(requests))
    self.assertAlmostEqual(4.509, requests[0].start)
    self.assertEqual("结果还是 n 度关系，", requests[1].text)
```

- [ ] **Step 2: Run the focused tests on the server and confirm red state**

Run: `uv run python -m unittest tests.test_audio_segment_regenerator.ParserTests -v`

Expected: import failure because `audio_segment_regenerator.py` contracts do not exist yet.

- [ ] **Step 3: Implement typed parsers and loaders**

Use frozen dataclasses and explicit validation errors.

```python
@dataclass(frozen=True)
class SubtitleItem:
    """Represent one normalized subtitle interval."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class ReplacementRequest:
    """Represent one subtitle-aligned audio replacement request."""

    start: float
    end: float
    text: str
    speech_speed: float
```

Parse SRT with a block/time-line regular expression supporting comma milliseconds. Dispatch `load_subtitles()` by lowercase `.srt` or `.json` suffix and reject every other suffix.

- [ ] **Step 4: Run parser tests on the server**

Run: `uv run python -m unittest tests.test_audio_segment_regenerator.ParserTests -v`

Expected: all parser tests pass.

### Task 2: Validate ranges and rebuild subtitle timelines

**Files:**
- Modify: `audio_segment_regenerator.py`
- Modify: `tests/test_audio_segment_regenerator.py`

**Interfaces:**
- Consumes: `list[SubtitleItem]`, `list[ReplacementRequest]`, source duration, and generated replacement durations.
- Produces: `validate_regeneration_inputs(...) -> None`, `rebuild_subtitle_timeline(...) -> list[SubtitleItem]`.

- [ ] **Step 1: Add failing validation and timeline tests**

Cover ascending non-overlapping ranges, out-of-order ranges, overlaps, out-of-bounds ranges, 10ms boundary tolerance, partial subtitle coverage, longer/shorter replacement clips, multiple cumulative offsets, and one range covering multiple subtitle items.

```python
def test_rebuild_timeline_applies_cumulative_offsets(self) -> None:
    rebuilt = rebuild_subtitle_timeline(
        subtitles=self.subtitles,
        requests=self.requests,
        generated_durations=[2.5, 1.8],
        display_texts=["新句子一。", "新句子二。"],
    )
    self.assertAlmostEqual(4.509, rebuilt[1].start)
    self.assertAlmostEqual(7.009, rebuilt[1].end)
    self.assertAlmostEqual(21.792, rebuilt[-1].start)
```

- [ ] **Step 2: Run the focused tests on the server and confirm red state**

Run: `uv run python -m unittest tests.test_audio_segment_regenerator.TimelineTests -v`

Expected: failures for missing validation and timeline functions.

- [ ] **Step 3: Implement validation and timeline rebuilding**

Use `BOUNDARY_TOLERANCE_SECONDS = 0.010`. Require source subtitles to be ordered and non-overlapping. For each request, identify every subtitle with a real intersection, require the first start and last end to match the request boundaries within tolerance, remove those items, insert one replacement subtitle over the exact generated duration, and shift later source subtitles by cumulative duration delta.

```python
def rebuild_subtitle_timeline(
    subtitles: Sequence[SubtitleItem],
    requests: Sequence[ReplacementRequest],
    generated_durations: Sequence[float],
    display_texts: Sequence[str],
) -> list[SubtitleItem]:
    """Replace covered subtitle items and shift later items by duration deltas."""
```

- [ ] **Step 4: Run parser and timeline tests on the server**

Run: `uv run python -m unittest tests.test_audio_segment_regenerator.ParserTests tests.test_audio_segment_regenerator.TimelineTests -v`

Expected: all selected tests pass.

### Task 3: Splice waveforms and safely publish audio/subtitles

**Files:**
- Modify: `audio_segment_regenerator.py`
- Modify: `tests/test_audio_segment_regenerator.py`

**Interfaces:**
- Consumes: source paths, parsed requests, output paths, `SegmentGenerator`, and `SubtitleCleaner` callbacks.
- Produces: `regenerate_audio_segments(options: RegenerationOptions, ...) -> RegenerationResult`.

- [ ] **Step 1: Add failing waveform and publication tests**

Use a fake segment generator that writes deterministic WAV clips. Cover source slicing, replacement clips shorter and longer than source windows, sample-rate resampling, mono-to-stereo alignment, 10ms replacement fades, exact concatenated sample count, source/output path collision, existing output rejection, generator failure cleanup, and matching SRT/JSON timelines.

```python
def fake_segment_generator(text: str, output_path: str) -> None:
    """Write a deterministic silent clip whose duration is selected by text."""
    duration = 2.5 if text == "long" else 1.0
    waveform = torch.zeros(1, int(22050 * duration), dtype=torch.float32)
    torchaudio.save(output_path, waveform, 22050)
```

- [ ] **Step 2: Run orchestration tests on the server and confirm red state**

Run: `uv run python -m unittest tests.test_audio_segment_regenerator.AudioRegenerationTests -v`

Expected: failures for missing orchestration and waveform functions.

- [ ] **Step 3: Implement audio normalization and splice helpers**

Load the entire source waveform once. Convert request seconds to source sample indices with `round(seconds * sample_rate)`. Resample generated clips with `torchaudio.functional.resample`, align channels by repeating mono or averaging to mono, apply a linear fade to both sides of each splice boundary, and concatenate alternating retained/replacement tensors without overlap.

```python
SegmentGenerator = Callable[[ReplacementRequest, str], None]
SubtitleCleaner = Callable[[str], str]


@dataclass(frozen=True)
class RegenerationOptions:
    """Collect paths and settings for one regeneration operation."""

    source_audio: str
    source_subtitle: str
    output_audio: str
    output_srt: str | None
    output_json: str | None
```

- [ ] **Step 4: Implement serializers and safe publication**

Write the MP3, SRT, and JSON into one temporary directory. Re-open the temporary MP3 with `torchaudio.info`; use its actual frame count for JSON `total_seconds`. Validate all output targets before generation. Publish only after every temporary artifact succeeds, track newly moved outputs, and unlink only those new outputs if a later move fails.

- [ ] **Step 5: Run all core module tests on the server**

Run: `uv run python -m unittest tests.test_audio_segment_regenerator -v`

Expected: all core tests pass without initializing IndexTTS2.

### Task 4: Integrate regeneration mode into `cli_v2.py`

**Files:**
- Modify: `cli_v2.py`
- Modify: `tests/test_audio_segment_regenerator.py`

**Interfaces:**
- Consumes: `RegenerationOptions`, `parse_replacements()`, and `regenerate_audio_segments()`.
- Produces: backward-compatible full-text execution and the new three-input regeneration mode.

- [ ] **Step 1: Add failing mode-selection tests**

Extract a typed `resolve_cli_mode(args: argparse.Namespace) -> str` or equivalent helper. Test full-text mode, valid regeneration mode, mixed `--text` and regeneration arguments, incomplete regeneration arguments, missing subtitle output, non-MP3 paths, and output/source collisions.

- [ ] **Step 2: Run CLI-related tests on the server and confirm red state**

Run: `uv run python -m unittest tests.test_audio_segment_regenerator.CliModeTests -v`

Expected: failures because regeneration arguments and mode selection are absent.

- [ ] **Step 3: Add arguments and conditional validation**

Change `--text` from argparse-required to conditionally required. Add `--source_audio`, `--source_subtitle`, and `--regenerate_segments`. Require at least one of `--srt` and `--json_subtitle` in regeneration mode. Require `.mp3` source/output suffixes. Preserve every existing full-text option.

- [ ] **Step 4: Inject current model and markup behavior**

Create a documented local adapter that reuses `parse_text_actions()` and `concatenate_audio_actions()` so current pause and speed behavior applies only to the generated temporary WAV. Adapt `clean_text_for_subtitles()` for display text; the generated replacement WAV's actual duration is the single subtitle interval.

```python
def generate_replacement_segment(
    request: ReplacementRequest, output_path: str
) -> None:
    """Synthesize one replacement segment with the current CLI model options."""
    concatenate_audio_actions(
        actions=parse_text_actions(request.text, markup_version=args.markup_version),
        tts=tts,
        voice=args.voice,
        emo=args.emo,
        alpha=args.alpha,
        emo_text=args.emo_text,
        max_tokens=args.max_tokens,
        speed=request.speech_speed,
        output_path=output_path,
        need_timestamps=False,
        markup_version=args.markup_version,
    )
```

- [ ] **Step 5: Run regression tests on the server**

Run: `uv run python -m unittest discover -s tests -p 'test_audio_segment_regenerator.py' -v`

Expected: all tests pass. Existing full-text argument behavior remains covered without loading the model.

### Task 5: Document server verification and complete static review

**Files:**
- Modify: `docs/README_zh.md`
- Verify: `cli_v2.py`
- Verify: `audio_segment_regenerator.py`
- Verify: `tests/test_audio_segment_regenerator.py`

**Interfaces:**
- Produces: exact server unit-test commands, one GPU smoke command, failure commands, and a manual acceptance checklist.

- [ ] **Step 1: Add the regeneration guide to `docs/README_zh.md`**

Document the example with two ranges, per-segment `speechSpeed`, IndexTTS per-segment generation, both subtitle input formats, output behavior, 10ms subtitle boundary tolerance, no-overwrite policy, natural replacement duration, and MP3 re-encoding limitation.

- [ ] **Step 2: Add exact server commands**

```bash
uv run python -m unittest tests.test_audio_segment_regenerator.ParserTests tests.test_audio_segment_regenerator.TimelineTests tests.test_audio_segment_regenerator.CliModeTests tests.test_audio_segment_regenerator.PathValidationTests -v
uv run python -m unittest tests.test_audio_segment_regenerator.AudioRegenerationTests -v
uv run python -m py_compile cli_v2.py audio_segment_regenerator.py tests/test_audio_segment_regenerator.py
```

Add the full GPU smoke command from the approved design plus checks for untouched input hashes, audible seams, cumulative subtitle offsets, SRT/JSON equality, and final subtitle end not exceeding MP3 duration.

- [ ] **Step 3: Run only locally available static checks**

Run: `python3 -m py_compile cli_v2.py audio_segment_regenerator.py tests/test_audio_segment_regenerator.py`

Expected: compilation succeeds if local Python can parse the files. This does not prove runtime dependency or GPU behavior.

Run: `git diff --check`

Expected: no whitespace errors.

- [ ] **Step 4: Inspect the final working tree without committing**

Run: `git status --short`

Expected: only the approved CLI, module, tests, README, design, and implementation-plan changes are present. Do not stage or commit them.
