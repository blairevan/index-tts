# Segment Speech Speed Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Carry `speechSpeed` on every regeneration segment and synthesize each IndexTTS segment with its own speed.

**Architecture:** Extend the typed replacement request and generator callback in `audio_segment_regenerator.py`. Pass each request's speed through the IndexTTS CLI adapter; reusable audio splicing remains capable of per-segment speeds for all engines.

**Tech Stack:** Python 3.10+, standard library, existing unittest suite.

## Global Constraints

- Do not add dependencies.
- Preserve current user changes in `audio_padding.py`, `tests/test_audio_padding.py`, and boundary-silence handling.
- Require four values per regeneration segment: start, end, text, speechSpeed.
- Allow different positive finite speeds on different segments.
- Do not commit Git changes.

---

### Task 1: Parse and validate segment speech speed

**Files:**
- Modify: `audio_segment_regenerator.py`
- Modify: `tests/test_audio_segment_regenerator.py`

**Interfaces:**
- Produces: `ReplacementRequest.speech_speed: float` and strict positive-finite speed parsing.
- Consumes: four-value JSON segment arrays.

- [ ] Add parser tests for valid speeds, missing speed, boolean, zero, negative, and infinity.
- [ ] Run pure tests and confirm the new tests fail before implementation.
- [ ] Add the typed field and strict positive-finite parsing; do not add a task-level equality validator.
- [ ] Change `SegmentGenerator` to `Callable[[ReplacementRequest, str], None]` and pass the full request from the orchestrator.
- [ ] Run pure tests and confirm they pass.

### Task 2: Integrate per-segment speed and update documentation

**Files:**
- Modify: `cli_v2.py`
- Modify: `tests/test_audio_segment_regenerator.py`
- Modify: `docs/README_zh.md`
- Modify: `docs/audio_segment_regeneration_reusable_guide_zh.md`

**Interfaces:**
- Consumes: `ReplacementRequest.speech_speed`.
- Produces: IndexTTS per-request generation speed.

- [ ] Update the generator adapter to receive `ReplacementRequest` and call `concatenate_audio_actions(speed=request.speech_speed)`.
- [ ] Reject non-default task-level `--speed` in regeneration mode.
- [ ] Update fake generators and assertions in audio tests.
- [ ] Update both user documents and add dated revision records.
- [ ] Run `python3 -m py_compile cli_v2.py audio_segment_regenerator.py tests/test_audio_segment_regenerator.py tests/test_audio_padding.py`.
- [ ] Run local pure tests, `git diff --check`, and preserve server/GPU validation commands without claiming they ran locally.
