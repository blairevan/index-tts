"""Offline cold-process checks. Run from the target checkout with its own Python.

A08 only compares fresh local artifacts. Human listening, server publication and
rollback, interrupted writes and OS-level network isolation need separate checks.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

# The standalone child audit hook runs from an isolated temporary directory.
if __name__ != "sitecustomize":
    if __package__:
        from . import tts_upgrade_metrics as metrics
    else:
        import tts_upgrade_metrics as metrics

    stamp = metrics.stamp
    validate_cues = metrics.validate_cues
    validate_edit = metrics.validate_edit
    validate_failure = metrics.validate_failure
    validate_output = metrics.validate_output
    validate_selection = metrics.validate_selection
    verify_metrics = metrics.verify_metrics
    EXTENSIONS = metrics.EXTENSIONS

ALL = ",".join(f"A{i:02}" for i in range(1, 10))
BASE = "欢迎来到数字人创课。今天学习AI应用。课程从2008年开始。参与人数增加了12.5%。下面请大家一起看示例。"
MARKED = "请[行|xing2]走到展示区。[pause:0.8]这里介绍[replace:傩|挪]舞。"
CONNECT = "请打开[connect:课程门户首页]副屏组件。"
MIXED = "[connect:在2008年]入选。[connect:鲁塘2008年后]的发展。[connect:还和“双龙戏珠”的传说有关]。"
FIRST = "A01_voice01"
EDIT = (0, "现在进入课堂。", 1.2)
ERRORS = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    ArithmeticError,
    AttributeError,
    subprocess.SubprocessError,
)


@dataclass(frozen=True)
class Job:
    """Represent one invocation, including any expected rejection."""

    name: str
    text: str = BASE
    flags: tuple[str, ...] = ()
    edits: tuple[tuple[int, str | list[str], float], ...] = ()
    reject: str = ""


def plan(cases: str) -> list[Job]:
    """Resolve independent groups and their single same-run baseline."""
    selected = {name.strip() for name in cases.split(",")}
    if not selected <= set(ALL.split(",")):
        raise ValueError(f"Select comma-separated cases from {ALL}")
    if selected.intersection({"A05", "A06", "A07", "A08", "A09"}):
        selected.add(FIRST)
    modern = re.sub(r"([\[|\]])", "\x01" + r"\1", MARKED)
    jobs = [
        Job(FIRST),
        Job("A01_voice02"),
        Job("A02_legacy", MARKED),
        Job("A02_modern", modern, ("--markup_version", "26071300")),
        *(
            Job(
                f"A03_{k}",
                CONNECT,
                ("--connect_candidates", str(k), "--connect_processing", mode),
            )
            for k, mode in [(1, "off"), (3, "conservative"), (5, "conservative")]
        ),
        Job("A04_mixed", MIXED),
        Job("A05_slow"),
        Job("A05_fast"),
        Job("A06_reference"),
        Job("A06_text", flags=("--emo_text",)),
        Job("A07_single", edits=(EDIT,)),
        Job("A07_multi", edits=((0, ["课程现在开始。", "本节介绍语音合成。"], 1.0),)),
        Job("A07_split", edits=((0, "欢迎来到课堂。", 0.8), (2, "请看下一页。", 1.2))),
        Job("A08_short", "欢迎来到数字人创课。"),
        Job(
            "A08_long",
            BASE
            + "本节将介绍语音合成的基础知识。请注意听每个数字的发音。接下来我们将用两个例子学习如何核对字幕时间。",
        ),
        Job(
            "A09_count",
            flags=("--connect_candidates", "0"),
            reject="candidate count must be between",
        ),
        Job(
            "A09_collision",
            edits=(EDIT,),
            reject="Output path must not match an input path",
        ),
        Job("A09_overlap", edits=(EDIT, EDIT), reject="overlaps replacement"),
    ]
    return [j for j in jobs if j.name[:3] in selected or j.name in selected]


def command(job: Job, voices: Path, root: Path, source: dict) -> list[str]:
    """Build production-style CLI arguments, using the checkout's runtime defaults."""
    folder = root / job.name
    voice = "voice_02.wav" if job.name == "A01_voice02" else "voice_01.wav"
    silence = "0" if job.edits or job.name == "A05_fast" else "300"
    offset = "50" if job.name == "A05_slow" else "auto"
    args = [sys.executable, "-B", "cli_v2.py", "--fp16", "-v", str(voices / voice)]
    args += ["-o", str(folder / "audio.mp3"), "--srt", str(folder / "audio.srt")]
    args += ["--json_subtitle", str(folder / "audio.json"), "--max_char_len", "40"]
    args += ["--leading_silence", silence, "--trailing_silence", silence]
    args += ["--subtitle_offset", offset, *job.flags]
    if not job.edits:
        speed = {"A05_slow": "0.8", "A05_fast": "1.2"}.get(job.name, "1.0")
        if job.name == "A06_reference":
            args.extend(["--emo", str(voices / "voice_02.wav")])
        return args + ["-t", job.text, "--speed", speed]
    rows = source["sentences"]
    requests = []
    for i, text, speed in job.edits:
        end = i + len(text) - 1 if isinstance(text, list) else i
        requests.append([stamp(rows[i]["start"]), stamp(rows[end]["end"]), text, speed])
    subtitle = "audio.srt" if job.name == "A07_multi" else "audio.json"
    audio = (
        folder / "audio.mp3"
        if job.name == "A09_collision"
        else root / FIRST / "audio.mp3"
    )
    return args + [
        "--source_audio",
        str(audio),
        "--source_subtitle",
        str(root / FIRST / subtitle),
        "--regenerate_segments",
        json.dumps(requests, ensure_ascii=False),
    ]


def guard(event: str, args: tuple) -> None:
    """Block Internet address resolution and outbound Python sockets in child processes."""
    if event in {
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
    } or (event in {"socket.connect", "socket.sendto"} and isinstance(args[-1], tuple)):
        if __name__ == "sitecustomize":
            Path(__file__).with_name("blocked").write_text(event, encoding="ascii")
        raise PermissionError("Offline upgrade checks prohibit network access")


def invoke(args: list[str], folder: Path, record: dict) -> int:
    """Run one CLI offline and sample device-wide GPU usage every half second."""
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        UV_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    gpu = shutil.which("nvidia-smi")
    query = ["--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    record["device_peak_mib"] = None
    with tempfile.TemporaryDirectory() as hook, (folder / "cli.log").open("xb") as log:
        # Inject a child-only Python audit hook without changing the checkout.
        (Path(hook) / "sitecustomize.py").symlink_to(Path(__file__).resolve())
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [hook, env.get("PYTHONPATH")]))
        with subprocess.Popen(
            args, stdout=log, stderr=subprocess.STDOUT, env=env
        ) as proc:
            try:
                while proc.poll() is None:
                    if gpu:
                        try:
                            output = subprocess.check_output([gpu, *query], timeout=5)
                            sample = [int(line) for line in output.splitlines()]
                            peak = record["device_peak_mib"] or sample
                            record["device_peak_mib"] = [
                                max(a, b) for a, b in zip(peak, sample)
                            ]
                        except (ValueError, OSError, subprocess.SubprocessError) as exc:
                            record["gpu_error"] = str(exc)
                            gpu = None
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.kill()
            blocked = Path(hook) / "blocked"
            record["network_attempt"] = (
                blocked.read_text() if blocked.exists() else None
            )
            if proc.returncode == 0 and record["network_attempt"]:
                raise ValueError(
                    f"Blocked network attempt: {record['network_attempt']}"
                )
            return proc.returncode


def digest(paths: list[Path]) -> dict[str, str]:
    """Detect accidental overwrite of immutable references and previous outputs."""
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def run(voices: Path, root: Path, cases: str) -> int:
    """Create a fresh report, preserving every completed case even on later failures."""
    jobs = plan(cases)
    protected = [voices / f"voice_{i:02}.wav" for i in (1, 2)]
    original = digest(protected)
    if len(set(original.values())) != 2 or not all(p.stat().st_size for p in protected):
        raise ValueError("Two distinct, non-empty reference WAVs required")
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "planned": [job.name for job in jobs],
        "voices": original.copy(),
        "results": [],
        "scope": "Local CLI only. A08 simulates duration changes, not server publication or rollback.",
    }
    source = {}
    for job in jobs:
        folder = root / job.name
        folder.mkdir()
        record = {"name": job.name, "passed": False}
        print(f"Starting {job.name}", flush=True)
        try:
            args = command(job, voices, root, source)
            record["command"] = args
            if job.name == "A09_collision":
                copy = folder / "audio.mp3"
                shutil.copyfile(root / FIRST / "audio.mp3", copy)
                protected.append(copy)
                original.update(digest([copy]))
            started = time.monotonic()
            try:
                code = invoke(args, folder, record)
                record["exit_code"] = code
                if record.get("network_attempt"):
                    raise ValueError("Blocked network attempt during CLI execution")
            finally:
                record["elapsed_seconds"] = round(time.monotonic() - started, 3)
                if digest(protected) != original:
                    raise ValueError(
                        "A reference or previously published artifact changed"
                    )
            if job.reject:
                validate_failure(
                    folder,
                    code,
                    job.reject,
                    (folder / "cli.log").read_text(errors="replace"),
                )
            else:
                if code != 0:
                    raise ValueError(f"CLI exit {code}, see cli.log")
                result = validate_output(folder, job, source)
                if job.name == FIRST:
                    source = result
                record.update(
                    duration=result["total_seconds"],
                    sample_rate=result["sample_rate"],
                    cues=len(result["sentences"]),
                )
                if job.edits:
                    record["groups"] = result["regeneration_groups"]
                outputs = [folder / f"audio.{ext}" for ext in EXTENSIONS]
                record["artifacts"] = digest(outputs)
                protected.extend(outputs)
                original.update(record["artifacts"])
                if "connect" in result:
                    record["connect"] = result["connect"]
                verify_metrics(
                    job,
                    result,
                    (folder / "cli.log").read_text(errors="replace"),
                    record,
                )
            record["passed"] = True
        except ERRORS as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        report["results"].append(record)
        temp = root / "results.tmp"
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        temp.replace(root / "results.json")
        print(job.name, record.get("error", "PASS"), flush=True)
    return int(not all(item["passed"] for item in report["results"]))


def recheck(root: Path, cases: str | None = None) -> dict:
    """Read recorded artifacts in place without trusting paths or executing saved commands."""
    original = json.loads((root / "results.json").read_text())
    jobs = {job.name: job for job in plan(ALL)}
    items = original["results"]
    names = [item["name"] for item in items]
    if not names or len(set(names)) != len(names) or not set(names) <= set(jobs):
        raise ValueError("Missing, duplicate or unknown case names")
    expected = (
        [job.name for job in plan(cases)] if cases else original.get("planned", names)
    )
    missing = sorted(set(expected) - set(names))
    checked = []
    source = {}
    for previous in items:
        job = jobs[previous["name"]]
        folder = root / job.name
        record = dict(
            name=job.name, passed=False, original_passed=previous.get("passed")
        )
        try:
            code = previous["exit_code"]
            if previous.get("network_attempt"):
                raise ValueError("Blocked network attempt recorded")
            log = (folder / "cli.log").read_text(errors="replace")
            if job.reject:
                validate_failure(folder, code, job.reject, log)
                if (
                    job.name == "A09_collision"
                    and (folder / "audio.mp3").read_bytes()
                    != (root / FIRST / "audio.mp3").read_bytes()
                ):
                    raise ValueError("Collision modified source bytes")
            else:
                if code != 0:
                    raise ValueError(f"CLI exit {code}")
                for path, checksum in digest(
                    [folder / f"audio.{ext}" for ext in EXTENSIONS]
                ).items():
                    expected_hashes = {
                        Path(k).name: v for k, v in previous["artifacts"].items()
                    }
                    if expected_hashes[Path(path).name] != checksum:
                        raise ValueError(f"Changed artifact: {Path(path).name}")
                result = validate_output(folder, job, source)
                if job.name == FIRST:
                    source = result
                if "connect" in result:
                    record["connect"] = result["connect"]
                verify_metrics(job, result, log, record)
            if previous.get("passed") is not True:
                raise ValueError(
                    "Original case failed: " + str(previous.get("error", "unknown"))
                )
            record["passed"] = True
        except ERRORS as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        checked.append(record)
    return dict(
        passed=not missing and all(r["passed"] for r in checked),
        missing=missing,
        results=checked,
    )


def main() -> int:
    """Parse paths relative to the target checkout and reject unsafe reuse."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recheck",
        type=Path,
        help="Read only a previous output directory. Print JSON without running inference.",
    )
    parser.add_argument("--voice-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--cases", help=f"Cases to run, or require on recheck (default run: {ALL})"
    )
    args = parser.parse_args()
    if args.recheck:
        if args.voice_dir or args.output_dir:
            parser.error("--recheck cannot be combined with output or voice paths")
        try:
            report = recheck(args.recheck, args.cases)
            print(json.dumps(report, ensure_ascii=False, allow_nan=False))
            return int(not report["passed"])
        except ERRORS as exc:
            print(json.dumps(dict(passed=False, error=str(exc)), ensure_ascii=False))
            return 1
    if not args.voice_dir or not args.output_dir:
        parser.error("A new run needs --voice-dir and --output-dir")
    if not Path("cli_v2.py").is_file():
        parser.error("Run from the target checkout containing cli_v2.py")
    try:
        return run(
            args.voice_dir.resolve(), args.output_dir.absolute(), args.cases or ALL
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "sitecustomize":
    sys.addaudithook(guard)
elif __name__ == "__main__":
    sys.exit(main())
