# Task 7 Report: Split CLI Orchestration Without Behavior Changes

## Status

PASS

## Files

- `cli_v2.py`
  - Added `SynthesisActionResult`.
  - Added the required action execution, waveform assembly, output padding,
    subtitle offset, synthesis mode, and regeneration mode interfaces.
  - Added a focused playback-speed stage.
  - Reduced `concatenate_audio_actions()` to stage delegation and reduced
    `main()` to startup validation, model initialization, and mode dispatch.
- `tests/test_cli_v2_subtitles.py`
  - Added characterization coverage for text plus pause, playback-speed
    timestamp scaling, asymmetric leading/trailing padding, and automatic
    subtitle offset preserving the first subtitle start.

## Characterization Baseline

The brief's literal command could not import the target because this checkout's
`tests/` directory is not a Python package:

```text
PYTHONPATH=/opt/app/aining/digital_human/index-tts/.worktrees/runtime-config-hardening \
  /opt/app/aining/digital_human/index-tts/.venv/bin/python \
  -m unittest tests.test_cli_v2_subtitles -v
```

Result: `ModuleNotFoundError: No module named 'tests.test_cli_v2_subtitles'`.
No compatibility `tests/__init__.py` was added. The equivalent file-scoped
discovery command was used instead:

```text
PYTHONPATH=/opt/app/aining/digital_human/index-tts/.worktrees/runtime-config-hardening \
  /opt/app/aining/digital_human/index-tts/.venv/bin/python \
  -m unittest discover -s tests -p 'test_cli_v2_subtitles.py' -v
```

Baseline after adding characterization tests and before production refactoring:
`Ran 31 tests ... OK`.

The existing connect characterization also confirmed selector construction,
candidate count, aligner revision, maximum-gap forwarding, speech speed, and
per-action debug paths.

## Extraction Evidence

The focused discovery command above was rerun after every extraction:

1. Action synthesis: `Ran 31 tests ... OK`.
2. Waveform concatenation: `Ran 31 tests ... OK`.
3. Playback speed and timestamp scaling: `Ran 31 tests ... OK`.
4. Leading/trailing output padding: `Ran 31 tests ... OK`.
5. Subtitle offset adjustment: `Ran 31 tests ... OK`.
6. Synthesis/regeneration mode dispatch: `Ran 31 tests ... OK`.

Post-review fixes preserved one-time timestamp rounding and cumulative
`coherent_group current_time` diagnostics. The final focused rerun remained
`Ran 31 tests ... OK`.

## Final Regression

```text
PYTHONPATH=/opt/app/aining/digital_human/index-tts/.worktrees/runtime-config-hardening \
  /opt/app/aining/digital_human/index-tts/.venv/bin/python \
  -m unittest discover -s tests -v
```

Result: `Ran 110 tests ... OK`.

```text
PYTHONPATH=/opt/app/aining/digital_human/index-tts/.worktrees/runtime-config-hardening \
  /opt/app/aining/digital_human/index-tts/.venv/bin/python \
  -m py_compile cli_v2.py tests/test_cli_v2_subtitles.py
```

Result: exit 0.

```text
/opt/app/aining/digital_human/index-tts/.venv/bin/ruff check \
  --ignore E402 cli_v2.py tests/test_cli_v2_subtitles.py
```

Result: `All checks passed!`. The ignored `E402` findings are the three
pre-existing test imports that intentionally follow dependency stubs; the same
findings reproduce from base commit `1ccd72d`.

```text
git diff --check -- cli_v2.py tests/test_cli_v2_subtitles.py
```

Result: exit 0.

## Source Integrity and Self-Review

- Required helper signatures were verified from the Python AST.
- `execute_synthesis_action_plan()` is 119 lines,
  `assemble_action_waveforms()` is 29 lines, `apply_output_padding()` is 33
  lines, and `adjust_subtitle_offsets()` is 30 lines.
- `concatenate_audio_actions()` is 190 lines and delegates action execution,
  assembly, speed transformation, padding, and offset adjustment.
- `main()` is 80 lines and delegates the two runtime modes.
- Runtime YAML precedence and lazy runtime import ordering remain unchanged.
- Cleaned synthesis text is computed while building the action plan so the
  exact markup-version behavior is retained without widening the required
  execution helper signature.
- Pause audio retains the previous synthesized waveform's sample rate and
  channel count.
- Timestamp rounding occurs once after cumulative timeline assembly.
- CLI defaults and existing argument forwarding were not changed; no
  compatibility aliases or dependencies were added.

## Concerns and Validation Limits

- The literal module-form focused command in the brief is unusable in the
  current non-package test layout; equivalent unittest discovery was used.
- Full tests emit existing TorchAudio deprecation warnings only.
- No real model initialization, GPU synthesis, audio listening, or file-format
  acceptance run was performed; this task is verified by characterization,
  unit regression, static compilation, lint, and diff checks.
