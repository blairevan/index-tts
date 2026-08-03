# IndexTTS `connect` Continuous Speech Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `connect` produce a measurable continuous-speech effect by selecting the best of three IndexTTS candidates with Chinese character-level forced alignment.

**Architecture:** Parse Markup into structured forced segments with exact synthesis-text character ranges. Generate ordinary segments once and `connect` segments three times inside the same IndexTTS inference context, align candidates with FunASR `fa-zh`, reject invalid candidates, and select the candidate with the smallest speed-adjusted internal gaps. Preserve existing audio publication and subtitle timing by using the selected waveform's real sample count.

**Tech Stack:** Python 3.10+, PyTorch 2.8, torchaudio 2.8, IndexTTS2, FunASR 1.3.22, ModelScope `fa-zh`, `unittest`, `uv`.

## Global Constraints

- `connect` constrains only CJK characters inside the tag; it never expands to neighboring text.
- A valid `connect` contains at least two CJK characters in `U+3400` through `U+9FFF`.
- Default candidate count is `3`; accepted configuration range is `1` through `5`.
- Speed-adjusted internal gaps rank candidates by default; an absolute maximum is an optional caller-calibrated SLA.
- Candidate duration outlier threshold is `20%`; RMS deviation threshold is `6dB`; clipped-sample threshold is `0.1%` at absolute amplitude `0.999`.
- Do not modify candidate waveforms to force continuity.
- If all candidates fail, fail the task and do not publish MP3, SRT, or JSON outputs.
- No-`connect` synthesis must not import or initialize FunASR and must retain the single-candidate path.
- Normal subtitles remain one-to-one with forced segments; regeneration remains one output subtitle per replacement request.
- Never split subtitle timing by punctuation, character count, or `max_char_len` after synthesis.
- Add `funasr==1.3.22`; do not add any other dependency without separate approval.
- Keep FunASR alignment on CPU by default and load the model only for `connect` work.
- Leave all changes in the working tree; do not create a Git commit.

---

## File Structure

- Create `connect_markup.py`: structured Markup parsing, text normalization mapping, `ConnectSpan`, and `ForcedSegment`.
- Create `connect_candidate_selector.py`: lazy FunASR adapter, timestamp normalization, candidate validation, scoring, selection, and debug publication.
- Modify `cli_v2.py`: use structured forced segments, expose connect options, derive debug paths, and pass final speech speed.
- Modify `indextts/infer_v2.py`: generate multiple candidates only for constrained forced segments and use the selected waveform in the existing segment pipeline.
- Modify `pyproject.toml` and `uv.lock`: pin `funasr==1.3.22`.
- Create `tests/test_connect_markup.py`: dependency-free Markup parser tests.
- Create `tests/test_connect_candidate_selector.py`: dependency-free scoring and selection tests with a fake aligner.
- Modify `tests/test_cli_v2_subtitles.py`: CLI-to-model forced-segment contract and no-connect regression.
- Modify `docs/README_zh.md`, `docs/markup_features_zh.md`, and `docs/audio_segment_regeneration_reusable_guide_zh.md`: exact semantics, deployment, debug output, and server commands.

---

### Task 1: Structured `connect` Markup Parsing

**Files:**
- Create: `connect_markup.py`
- Create: `tests/test_connect_markup.py`
- Modify: `cli_v2.py:120-220`

**Interfaces:**
- Consumes: raw old/new Markup strings, `max_char_len`, `markup_version`.
- Produces: `ConnectSpan`, `ForcedSegment`, `split_forced_segments(text, max_char_len, markup_version)`.

- [ ] **Step 1: Write failing parser tests**

```python
VALID_CONNECT = "\x01[connect:课程门户首页\x01]副屏组件，"
SINGLE_CONNECT = "\x01[connect:课\x01]程。"
PAUSE_CONNECT = "\x01[connect:课程\x01[pause:0.2\x01]门户\x01]。"


class ConnectMarkupTests(unittest.TestCase):
    def test_maps_new_connect_tag_to_synthesis_offsets(self) -> None:
        segments = split_forced_segments(
            VALID_CONNECT,
            max_char_len=40,
            markup_version="26071300",
        )
        self.assertEqual("课程门户首页副屏组件，", segments[0].synthesis_text)
        self.assertEqual("课程门户首页副屏组件，", segments[0].subtitle_text)
        self.assertEqual(
            (ConnectSpan("课程门户首页", 0, 6),),
            segments[0].connect_spans,
        )

    def test_rejects_single_character_connect(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two CJK"):
            split_forced_segments(
                SINGLE_CONNECT,
                max_char_len=40,
                markup_version="26071300",
            )

    def test_rejects_pause_inside_connect(self) -> None:
        with self.assertRaisesRegex(ValueError, "pause"):
            split_forced_segments(
                PAUSE_CONNECT,
                max_char_len=40,
                markup_version="26071300",
            )
```

- [ ] **Step 2: Run tests and confirm the red state**

Run:

```bash
python3 -m unittest tests.test_connect_markup -v
```

Expected: import failure for missing `connect_markup`.

- [ ] **Step 3: Implement immutable data models and parsing**

```python
@dataclass(frozen=True)
class ConnectSpan:
    """Represent one synthesis-text range that must sound continuous."""

    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class ForcedSegment:
    """Represent one pre-split IndexTTS segment and its constraints."""

    synthesis_text: str
    subtitle_text: str
    connect_spans: tuple[ConnectSpan, ...]


def split_forced_segments(
    text: str,
    max_char_len: int,
    markup_version: str | None = None,
) -> list[ForcedSegment]:
    """Split before synthesis and retain exact connect character offsets."""
```

Parser requirements:

1. Scan Markup into atomic tokens before punctuation and length splitting.
2. Build synthesis and subtitle strings simultaneously rather than cleaning twice and searching afterward.
3. Record `ConnectSpan.start_char` before appending connected synthesis text and `end_char` after appending it.
4. Reject non-CJK content, fewer than two CJK characters, nested tags, overlaps, `pause`, and sentence-ending punctuation inside `connect`.
5. Preserve current pronunciation and replacement behavior outside `connect`.
6. Keep English/numeric filename-like tokens atomic during pre-synthesis length splitting.

- [ ] **Step 4: Replace `SynthesisTextUnit` usage in `cli_v2.py`**

Import `ForcedSegment` and `split_forced_segments` from `connect_markup.py`. Remove duplicate tokenization and unit dataclasses from `cli_v2.py`. Keep `clean_text_for_synthesis()` and `clean_text_for_subtitles()` temporarily for non-connect compatibility until all tests pass.

- [ ] **Step 5: Run focused tests**

```bash
python3 -m unittest tests.test_connect_markup tests.test_cli_v2_subtitles -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Review the working-tree diff without committing**

```bash
git diff --check
git diff -- connect_markup.py cli_v2.py tests/test_connect_markup.py
```

---

### Task 2: Pure Candidate Validation and Stable Scoring

**Files:**
- Create: `connect_candidate_selector.py`
- Create: `tests/test_connect_candidate_selector.py`

**Interfaces:**
- Consumes: `ForcedSegment`, candidate waveform metadata, normalized `CharacterTimestamp` lists, final speech speed, `ConnectSelectionOptions`.
- Produces: `CandidateEvaluation`, `SelectionResult`, `evaluate_candidate()`, `select_best_candidate()`.

- [ ] **Step 1: Write failing scoring tests**

```python
class ConnectCandidateScoringTests(unittest.TestCase):
    def test_selects_smallest_internal_gap(self) -> None:
        result = select_best_candidate(
            segment=ForcedSegment(
                synthesis_text="课程门户首页副屏组件，",
                subtitle_text="课程门户首页副屏组件，",
                connect_spans=(ConnectSpan("课程门户首页", 0, 6),),
            ),
            candidates=[candidate_with_gap(70), candidate_with_gap(20), candidate_with_gap(40)],
            speech_speed=1.0,
            options=ConnectSelectionOptions(),
        )
        self.assertEqual(2, result.selected_candidate_index)

    def test_applies_final_speech_speed_to_gap(self) -> None:
        evaluation = evaluate_candidate(
            segment=connected_segment(),
            candidate=candidate_with_gap(70),
            speech_speed=0.8,
            duration_median_seconds=2.0,
            rms_median_db=-20.0,
            options=ConnectSelectionOptions(),
        )
        self.assertFalse(evaluation.accepted)
        self.assertIn("87.5ms", evaluation.reasons[0])

    def test_rejects_incomplete_alignment(self) -> None:
        evaluation = evaluate_candidate(
            segment=connected_segment(),
            candidate=candidate_missing_character(),
            speech_speed=1.0,
            duration_median_seconds=2.0,
            rms_median_db=-20.0,
            options=ConnectSelectionOptions(),
        )
        self.assertFalse(evaluation.accepted)
        self.assertIn("alignment character count", evaluation.reasons)
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
python3 -m unittest tests.test_connect_candidate_selector.ConnectCandidateScoringTests -v
```

Expected: import failure for missing selector module.

- [ ] **Step 3: Implement typed scoring models**

```python
@dataclass(frozen=True)
class CharacterTimestamp:
    """Represent one aligned synthesis character in milliseconds."""

    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class ConnectSelectionOptions:
    """Configure connect candidate validation and ranking."""

    candidate_count: int = 3
    max_gap_ms: float | None = None
    duration_outlier_ratio: float = 0.20
    max_clipped_sample_ratio: float = 0.001
    max_rms_deviation_db: float = 6.0


@dataclass(frozen=True)
class CandidateEvaluation:
    """Describe one candidate's validation result and stable score."""

    candidate_index: int
    accepted: bool
    reasons: tuple[str, ...]
    max_perceived_gap_ms: float
    total_perceived_gap_ms: float
    duration_deviation_seconds: float
```

Validate option ranges during construction or at the selector entrypoint. Candidate indices are one-based in logs and debug output.

- [ ] **Step 4: Implement exact gap mapping and ranking**

For each `ConnectSpan`, map character offsets directly into normalized alignment timestamps. For adjacent timestamps `left` and `right`:

```python
raw_gap_ms = max(0, right.start_ms - left.end_ms)
perceived_gap_ms = raw_gap_ms / speech_speed
```

Use the stable ranking tuple:

```python
score = (
    evaluation.max_perceived_gap_ms,
    evaluation.total_perceived_gap_ms,
    evaluation.duration_deviation_seconds,
    evaluation.candidate_index,
)
```

Reject empty/NaN waveforms, peak below `1e-4`, RMS below `1e-5`, clipped ratio above `0.001`, RMS deviation above `6dB`, duration deviation above `20%`, incomplete alignment, or invalid timestamp ordering. Reject by maximum perceived gap only when the caller explicitly configures a calibrated SLA.

- [ ] **Step 5: Run focused tests**

```bash
python3 -m unittest tests.test_connect_candidate_selector.ConnectCandidateScoringTests -v
```

Expected: all scoring tests pass.

- [ ] **Step 6: Review without committing**

```bash
git diff --check
git diff -- connect_candidate_selector.py tests/test_connect_candidate_selector.py
```

---

### Task 3: FunASR `fa-zh` Lazy Alignment Adapter

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Modify: `connect_candidate_selector.py`
- Modify: `tests/test_connect_candidate_selector.py`

**Interfaces:**
- Consumes: candidate WAV path, normalized synthesis transcript, local `fa-zh` model location.
- Produces: `FunASRAligner.align(wav_path, transcript) -> list[CharacterTimestamp]`.

- [ ] **Step 1: Add failing lazy-import and normalization tests**

```python
class FunASRAlignerTests(unittest.TestCase):
    def test_does_not_import_funasr_until_align(self) -> None:
        aligner = FunASRAligner(model="fa-zh", device="cpu")
        self.assertNotIn("funasr", sys.modules)
        with patch.dict(sys.modules, {"funasr": fake_funasr_module()}):
            timestamps = aligner.align("candidate.wav", "课程门户首页副屏组件")
        self.assertEqual("课", timestamps[0].text)

    def test_rejects_malformed_funasr_output(self) -> None:
        with patch.dict(sys.modules, {"funasr": malformed_funasr_module()}):
            aligner = FunASRAligner(model="fa-zh", device="cpu")
            with self.assertRaisesRegex(ValueError, "timestamp output"):
                aligner.align("candidate.wav", "课程")
```

- [ ] **Step 2: Confirm the tests fail**

```bash
python3 -m unittest tests.test_connect_candidate_selector.FunASRAlignerTests -v
```

Expected: failure because `FunASRAligner` is missing.

- [ ] **Step 3: Add and lock the approved dependency**

```bash
uv add 'funasr==1.3.22'
uv lock --check
```

Inspect the lock diff and verify that `torch==2.8.*`, `torchaudio==2.8.*`, and `transformers==4.52.1` remain unchanged:

```bash
rg -n 'name = "(funasr|torch|torchaudio|transformers)"' uv.lock
git diff -- pyproject.toml uv.lock
```

- [ ] **Step 4: Implement the lazy CPU adapter**

```python
class FunASRAligner:
    """Load FunASR lazily and normalize fa-zh character timestamps."""

    def __init__(self, model: str = "fa-zh", device: str = "cpu") -> None:
        self.model_name = model
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from funasr import AutoModel

            self._model = AutoModel(
                model=self.model_name,
                model_revision="v2.0.4",
                device=self.device,
                disable_update=True,
            )
        return self._model

    def align(self, wav_path: str, transcript: str) -> list[CharacterTimestamp]:
        result = self._get_model().generate(
            input=(wav_path, transcript),
            data_type=("sound", "text"),
        )
        return normalize_funasr_timestamps(result, transcript)
```

Normalize both common FunASR result shapes: a direct `timestamp` list and a `value` field containing timestamp pairs. Require integer millisecond bounds, exact normalized character count, and monotonic ordering.

- [ ] **Step 5: Run adapter tests without downloading the real model**

```bash
python3 -m unittest tests.test_connect_candidate_selector.FunASRAlignerTests -v
```

Expected: fake-adapter tests pass and do not access the network.

- [ ] **Step 6: Prepare the server-only offline model command**

```bash
uv run python -c 'from funasr import AutoModel; m=AutoModel(model="fa-zh", model_revision="v2.0.4", device="cpu"); print(m.model_path)'
```

Record the printed local model path in deployment configuration. Runtime smoke tests must then pass that local path as the aligner model value.

---

### Task 4: Candidate Debug Publication and Atomic Failure

**Files:**
- Modify: `connect_candidate_selector.py`
- Modify: `tests/test_connect_candidate_selector.py`

**Interfaces:**
- Consumes: candidate tensors/WAV paths, evaluations, `ForcedSegment`, debug directory.
- Produces: candidate WAVs, alignment JSON files, `selection.json`, selected candidate tensor.

- [ ] **Step 1: Write failing debug and failure tests**

```python
def test_writes_all_candidate_debug_files(tmp_path) -> None:
    result = selector_with_fake_aligner(tmp_path).select(
        segment=connected_segment(),
        candidate_waveforms=three_candidates(),
        sample_rate=22050,
        speech_speed=1.0,
        segment_index=1,
    )
    self.assertTrue((tmp_path / "segment_001" / "candidate_001.wav").is_file())
    self.assertTrue((tmp_path / "segment_001" / "selection.json").is_file())
    self.assertEqual(2, result.selected_candidate_index)

def test_all_candidates_rejected_raises_and_keeps_debug(tmp_path) -> None:
    selector = rejecting_selector(tmp_path)
    with self.assertRaisesRegex(ValueError, "no acceptable connect candidate"):
        selector.select(
            segment=connected_segment(),
            candidate_waveforms=three_candidates(),
            sample_rate=22050,
            speech_speed=1.0,
            segment_index=1,
        )
    self.assertTrue((tmp_path / "segment_001" / "selection.json").is_file())
```

- [ ] **Step 2: Confirm red state**

```bash
python3 -m unittest tests.test_connect_candidate_selector.ConnectDebugTests -v
```

Expected: failure because debug publication is missing.

- [ ] **Step 3: Implement safe debug output**

Write each WAV and JSON to a segment-specific directory. Refuse to overwrite any existing candidate or selection file. Use `json.dumps(..., ensure_ascii=False, indent=2)` and include:

```json
{
  "segmentIndex": 1,
  "synthesisText": "课程门户首页副屏组件，",
  "subtitleText": "课程门户首页副屏组件，",
  "connectSpans": [{"text": "课程门户首页", "startChar": 0, "endChar": 6}],
  "speechSpeed": 1.0,
  "selectedCandidateIndex": 2,
  "candidates": []
}
```

Populate `candidates` with audio filename, duration, RMS, clipping ratio, normalized timestamps, raw gaps, perceived gaps, acceptance, reasons, and score.

- [ ] **Step 4: Implement fail-closed selection**

Always write `selection.json` before returning or raising. If no evaluation is accepted, raise:

```text
No acceptable connect candidate for segment #1: max perceived gap 132.5ms exceeds 80.0ms.
```

- [ ] **Step 5: Run debug tests**

```bash
python3 -m unittest tests.test_connect_candidate_selector.ConnectDebugTests -v
```

Expected: all tests pass.

---

### Task 5: Integrate Best-of-3 into One IndexTTS Inference

**Files:**
- Modify: `indextts/infer_v2.py:355-725`
- Modify: `connect_candidate_selector.py`
- Modify: `tests/test_cli_v2_subtitles.py`

**Interfaces:**
- Consumes: `presegmented_segments: Sequence[ForcedSegment]`, `ConnectCandidateSelector`, speech speed, connect debug directory.
- Produces: one selected waveform per forced segment and existing `last_timestamps` output.

- [ ] **Step 1: Replace the current fake contract test with a failing candidate-count test**

```python
def test_connect_segment_generates_three_candidates_in_one_inference(self) -> None:
    tts = FakeIndexTTSWithCandidateHook()
    timestamps = concatenate_audio_actions(
        actions=[("text", VALID_CONNECT)],
        tts=tts,
        voice="voice.wav",
        emo=None,
        alpha=1.0,
        emo_text=False,
        max_tokens=120,
        speed=1.0,
        output_path="output.wav",
        need_timestamps=True,
        max_char_len=40,
        boundary_silence=0.0,
    )
    self.assertEqual(1, tts.infer_call_count)
    self.assertEqual(3, tts.connect_candidate_count)
    self.assertEqual("课程门户首页副屏组件，", timestamps[0]["text"])
```

Also add a no-connect regression asserting `connect_candidate_count == 1` and no selector creation.

- [ ] **Step 2: Confirm focused tests fail**

```bash
python3 -m unittest tests.test_cli_v2_subtitles -v
```

Expected: candidate-count assertions fail.

- [ ] **Step 3: Extend `IndexTTS2.infer()` and `infer_generator()` inputs**

Add keyword-only inputs:

```python
presegmented_segments=None,
connect_selector=None,
connect_speech_speed=1.0,
connect_debug_dir=None,
```

Retain `presegmented_texts` temporarily for backward compatibility, but reject calls that pass both segment forms.

- [ ] **Step 4: Generate candidates inside the existing segment loop**

Refactor the existing single-segment acoustic generation block into a nested function that returns one waveform tensor without changing global timestamps:

```python
def generate_candidate(sent_tokens):
    """Generate one waveform candidate with current speaker/emotion context."""
    return generate_segment_waveform(
        sent_tokens=sent_tokens,
        spk_cond_emb=spk_cond_emb,
        emo_cond_emb=emo_cond_emb,
        prompt_condition=prompt_condition,
        style=style,
        generation_kwargs=generation_kwargs,
    )
```

Move the current GPT, length-regulator, s2mel, BigVGAN, and per-segment fade operations into `generate_segment_waveform()` without altering numerical settings.

For each forced segment:

```python
candidate_count = (
    connect_selector.options.candidate_count
    if forced_segment.connect_spans
    else 1
)
candidate_wavs = [generate_candidate(sent) for _ in range(candidate_count)]
wav = (
    connect_selector.select(
        segment=forced_segment,
        candidate_waveforms=candidate_wavs,
        sample_rate=sampling_rate,
        speech_speed=connect_speech_speed,
        segment_index=seg_idx + 1,
        debug_dir=connect_debug_dir,
    ).waveform
    if forced_segment.connect_spans
    else candidate_wavs[0]
)
```

Append only the selected waveform to `wavs`; calculate timestamps and interval silence exactly once.

- [ ] **Step 5: Preserve whole-text emotion context**

Continue passing the complete cleaned text as `text` so `use_emo_text` analyzes the whole action. Forced segments only replace tokenizer splitting; they do not replace the full emotion prompt.

- [ ] **Step 6: Run CLI contract tests and compile the model file**

```bash
python3 -m unittest tests.test_cli_v2_subtitles -v
python3 -m py_compile indextts/infer_v2.py cli_v2.py connect_markup.py connect_candidate_selector.py
```

Expected: tests pass; compile command exits zero with no output.

---

### Task 6: CLI Options, Regeneration Integration, and Output Isolation

**Files:**
- Modify: `cli_v2.py`
- Modify: `audio_segment_regenerator.py`
- Modify: `tests/test_cli_v2_subtitles.py`
- Modify: `tests/test_audio_segment_regenerator.py`

**Interfaces:**
- Consumes: CLI connect options, normal `speed`, per-replacement `speechSpeed`, output path.
- Produces: selector configuration, derived debug path, unchanged subtitle contracts.

- [ ] **Step 1: Add failing CLI option and regeneration tests**

```python
def test_derives_connect_debug_dir_from_output(self) -> None:
    self.assertEqual(
        "/tmp/output_connect_debug",
        resolve_connect_debug_dir("/tmp/output.mp3", None),
    )

def test_regeneration_keeps_one_subtitle_for_connect_replacement(self) -> None:
    rebuilt = rebuild_subtitle_timeline(
        subtitles=[SubtitleItem(0.0, 2.0, "old")],
        requests=[ReplacementRequest(0.0, 2.0, VALID_CONNECT, 0.8)],
        generated_durations=[1.5],
        display_texts=["课程门户首页副屏组件，"],
    )
    self.assertEqual([SubtitleItem(0.0, 1.5, "课程门户首页副屏组件，")], rebuilt)
```

- [ ] **Step 2: Confirm tests fail**

```bash
python3 -m unittest tests.test_cli_v2_subtitles tests.test_audio_segment_regenerator.TimelineTests -v
```

Expected: missing debug resolver or contract assertion failure.

- [ ] **Step 3: Add CLI arguments and validation**

```text
--connect_candidates 3
--connect_max_gap_ms <optional calibrated SLA>
--connect_aligner_model fa-zh
--connect_aligner_device cpu
--connect_debug_dir <output_stem>_connect_debug
```

Validate candidate count `1..5`, max gap positive and finite, device exactly `cpu` for the first release, and explicit debug path not colliding with input/output files.

- [ ] **Step 4: Construct the selector only when needed**

After structured parsing, inspect all forced segments. If none has `connect_spans`, pass `connect_selector=None` and do not resolve or create a debug directory. Otherwise construct `ConnectCandidateSelector` with a lazy `FunASRAligner`.

- [ ] **Step 5: Pass final speed correctly**

- Normal mode passes `args.speed` as `connect_speech_speed`.
- Regeneration passes `request.speech_speed` for the current replacement.
- Keep final time-stretch scaling based on actual output frames.

- [ ] **Step 6: Preserve atomic publication**

Connect selection must complete before `_write_temporary_outputs()` or normal output publication. A selector exception must leave official MP3/SRT/JSON paths absent while retaining only the connect debug directory.

- [ ] **Step 7: Run all dependency-free regression tests**

```bash
python3 -m unittest \
  tests.test_connect_markup \
  tests.test_connect_candidate_selector \
  tests.test_cli_v2_subtitles \
  tests.test_audio_segment_regenerator.ParserTests \
  tests.test_audio_segment_regenerator.TimelineTests \
  tests.test_audio_segment_regenerator.CliModeTests \
  tests.test_audio_segment_regenerator.PathValidationTests -v
```

Expected: all tests pass without importing a real FunASR model or initializing IndexTTS.

---

### Task 7: Documentation and Server Acceptance

**Files:**
- Modify: `docs/README_zh.md`
- Modify: `docs/markup_features_zh.md`
- Modify: `docs/audio_segment_regeneration_reusable_guide_zh.md`
- Modify: `docs/superpowers/specs/2026-08-02-connect-continuous-speech-design.md` only if implementation details require a non-behavioral clarification.

**Interfaces:**
- Consumes: completed CLI and selector behavior.
- Produces: deployment, offline model, test, debug, and listening instructions.

- [ ] **Step 1: Update user-facing Markup semantics**

Document that `connect` guarantees candidate selection for continuity only inside the tag. Remove the previous inaccurate claim that stripping the tag alone guarantees continuous speech.

- [ ] **Step 2: Document dependency and offline prewarm**

Include:

```bash
uv sync
uv run python -c 'from funasr import AutoModel; m=AutoModel(model="fa-zh", model_revision="v2.0.4", device="cpu"); print(m.model_path)'
```

Record the model card and Apache-2.0 model license link in deployment documentation.

- [ ] **Step 3: Run local static and logic verification**

```bash
python3 -m py_compile \
  cli_v2.py \
  indextts/infer_v2.py \
  audio_segment_regenerator.py \
  connect_markup.py \
  connect_candidate_selector.py

python3 -m unittest \
  tests.test_connect_markup \
  tests.test_connect_candidate_selector \
  tests.test_cli_v2_subtitles \
  tests.test_audio_segment_regenerator.ParserTests \
  tests.test_audio_segment_regenerator.TimelineTests \
  tests.test_audio_segment_regenerator.CliModeTests \
  tests.test_audio_segment_regenerator.PathValidationTests -v

git diff --check
```

Expected: compile exits zero, all selected tests pass, and diff check prints nothing.

- [ ] **Step 4: Run server-only FunASR alignment smoke test**

Use a known Mandarin WAV and exact transcript:

```bash
uv run python -c 'from funasr import AutoModel; m=AutoModel(model="fa-zh", model_revision="v2.0.4", device="cpu", disable_update=True); print(m.generate(input=("/data/connect-test.wav", "/data/connect-test.txt"), data_type=("sound", "text")))'
```

Expected: one result with ordered character/word millisecond timestamps covering the transcript.

- [ ] **Step 5: Run GPU normal-synthesis A/B acceptance**

Generate the same script without and with `connect`, using a new output path each time. Confirm:

- No-connect log shows one candidate for every segment and does not load FunASR.
- Connect log shows three candidates only for the marked segment.
- `selection.json` selects the accepted candidate with the smallest maximum perceived gap; an explicitly configured SLA is also satisfied.
- `[connect:课程门户首页]副屏组件` changes only continuity inside “课程门户首页”.
- Subtitle count, text, and timestamps match forced segments.

- [ ] **Step 6: Run GPU regeneration acceptance**

Repeat the existing `--regenerate_segments` command with the connected phrase. Confirm one replacement request still produces one replacement subtitle, the selected candidate duration shifts later subtitles correctly, and official outputs are absent when all candidates are forced to fail with a test threshold below their measured gaps.

- [ ] **Step 7: Final working-tree review without committing**

```bash
git status --short
git diff --check
git diff --stat
```

Report local evidence separately from FunASR server evidence and GPU listening evidence.
