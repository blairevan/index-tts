# IndexTTS `connect` 连续发音服务器验收

最终实施方案总览见 [connect_conservative_waveform_processing_implementation_zh.md](connect_conservative_waveform_processing_implementation_zh.md)。

## 修订记录

| 日期 | 修订内容 |
|---|---|
| 2026-08-02 | 增加默认保守波形处理、处理后二次对齐、原版回退、`off` A/B 和真实采样数时间轴验收。 |

## 1. 验收目标

确认以下行为同时成立：

- 无 `connect` 的 segment 仍只生成一个候选，不加载 FunASR。
- 含 `connect` 的 segment 默认生成三个候选。
- 三个候选分别尝试保守低能量处理，处理版必须重新对齐和复检。
- 处理不安全或处理后校验失败时保留对应原版，不因一次编辑失败终止任务。
- 每个局部替换独立使用自己的 `speechSpeed` 评分。
- 选中候选的实际采样数参与音频拼接和字幕累计偏移。
- 一个 `regenerate_segments` 项仍只生成一条替换字幕。
- 对齐失败或候选全部不合格时命令返回非零，正式 MP3、SRT、JSON 不发布。

## 2. 安装与静态测试

```bash
cd /root/digital_human/index-tts
uv sync --frozen
uv lock --check

uv run python -m unittest discover -s tests -v
uv run python -m py_compile \
  cli_v2.py \
  indextts/infer_v2.py \
  audio_segment_regenerator.py \
  connect_markup.py \
  connect_candidate_selector.py \
  connect_candidate_pipeline.py \
  connect_waveform_processor.py
```

预期：全部测试显示 `OK`；`uv lock --check` 和 `py_compile` 无错误。

## 3. 下载并检查 `fa-zh`

首次部署允许联网下载一次：

```bash
uv run python -c 'from funasr import AutoModel; m=AutoModel(model="fa-zh", model_revision="v2.0.4", device="cpu"); print(m.model_path)'
```

记录输出的模型目录。断网或生产运行前执行模型自带样例：

```bash
uv run python -c 'from funasr import AutoModel; m=AutoModel(model="fa-zh", model_revision="v2.0.4", device="cpu", disable_update=True); print(m.generate(input=(f"{m.model_path}/example/asr_example.wav", f"{m.model_path}/example/text.txt"), data_type=("sound", "text")))'
```

预期：返回 `timestamp` 数组，时间单位为毫秒，数量与排除静音后的文稿 token 一致。

## 4. 局部替换 GPU 验收

先设置当前服务器上的真实输入路径，并保证所有输出路径不存在：

```bash
export INDEXTTS_VOICE=/root/digital_human/input/audio/digital_human_1169004960.wav
export INDEXTTS_SOURCE_AUDIO=/root/digital_human/index-tts/output/audio_file_4023787056.mp3
export INDEXTTS_SOURCE_SUBTITLE=/tmp/micro-studio-connect-test/source.json
export INDEXTTS_TEST_DIR=/tmp/micro-studio-connect-test/result
mkdir -p "$INDEXTTS_TEST_DIR"
```

执行带 `connect` 的局部替换。JSON 中的 `\u0001` 会由 `json.loads` 还原为新版 Markup 控制字符：

```bash
uv run cli_v2.py \
  --fp16 \
  -v "$INDEXTTS_VOICE" \
  -o "$INDEXTTS_TEST_DIR/candidate-connect.mp3" \
  --source_audio "$INDEXTTS_SOURCE_AUDIO" \
  --source_subtitle "$INDEXTTS_SOURCE_SUBTITLE" \
  --regenerate_segments '[["00:00:02.416","00:00:06.444","\u0001[connect:课程门户首页\u0001]副屏组件，",1]]' \
  --srt "$INDEXTTS_TEST_DIR/candidate-connect.srt" \
  --json_subtitle "$INDEXTTS_TEST_DIR/candidate-connect.json" \
  --max_char_len 40 \
  --boundary_silence 0 \
  --connect_candidates 3 \
  --connect_aligner_device cpu \
  --connect_processing conservative \
  --connect_max_shorten_ms 120 \
  --connect_debug_dir "$INDEXTTS_TEST_DIR/connect-debug"
```

预期调试结构：

```text
connect-debug/
  replacement_001/
    action_001/
      segment_001/
        candidate_001_original.wav
        candidate_001_original_alignment.json
        candidate_001_processed.wav          # 仅实际删除采样时存在
        candidate_001_processed_alignment.json
        candidate_001_edits.json
        candidate_002_original.wav
        candidate_002_original_alignment.json
        candidate_002_edits.json
        candidate_003_original.wav
        candidate_003_original_alignment.json
        candidate_003_edits.json
        selection.json
```

## 5. 自动检查选择结果

```bash
uv run python - <<'PY'
import json
from pathlib import Path

path = Path("/tmp/micro-studio-connect-test/result/connect-debug/replacement_001/action_001/segment_001/selection.json")
data = json.loads(path.read_text(encoding="utf-8"))
selected = data["selectedCandidateIndex"]
assert selected in {1, 2, 3}, data
selected_version = data["selectedVersion"]
assert selected_version in {"original", "processed"}, data
candidate = next(
    item for item in data["candidates"]
    if item["candidateIndex"] == selected
    and item["version"] == selected_version
)
assert candidate["accepted"] is True, candidate
accepted = [item for item in data["candidates"] if item["accepted"]]
assert candidate["score"][0] == min(item["score"][0] for item in accepted), data
if selected_version == "processed":
    assert data["totalRemovedSamples"] > 0, data
assert data["connectSpans"] == [
    {"text": "课程门户首页", "startChar": 0, "endChar": 6}
], data
print({
    "selected": selected,
    "version": selected_version,
    "maxLowEnergyPauseMs": candidate["score"][0],
    "totalRemovedSamples": data["totalRemovedSamples"],
})
PY
```

## 6. 字幕和音频时间轴检查

```bash
uv run python - <<'PY'
import json
import torchaudio
from pathlib import Path

audio = Path("/tmp/micro-studio-connect-test/result/candidate-connect.mp3")
subtitle = Path("/tmp/micro-studio-connect-test/result/candidate-connect.json")
info = torchaudio.info(str(audio))
data = json.loads(subtitle.read_text(encoding="utf-8"))
duration = info.num_frames / info.sample_rate
sentences = data["sentences"]
assert sentences, data
assert sentences[-1]["end"] <= duration + 0.01, (sentences[-1], duration)
assert sum(item["text"] == "课程门户首页副屏组件，" for item in sentences) == 1
print({"audioSeconds": duration, "subtitleCount": len(sentences)})
PY
```

重点人工听感：只要求“课程门户首页”内部连续；“首页”和“副屏组件”之间仍允许模型保留自然韵律。

逐一试听每个 `candidate_*_original.wav`、所有实际存在的 `candidate_*_processed.wav`，再试听最终 MP3。处理版不得出现削字、重复尾音、爆音、相位突变或音量突然抬高；若 `selection.json` 选择原版，应结合对应 `candidate_*_edits.json` 的跳过原因确认属于安全回退。

## 7. 保守处理关闭 A/B

使用新的输出和调试目录执行候选择优但禁用波形编辑：

```bash
uv run cli_v2.py \
  --fp16 \
  -v "$INDEXTTS_VOICE" \
  -o "$INDEXTTS_TEST_DIR/candidate-connect-off.mp3" \
  --source_audio "$INDEXTTS_SOURCE_AUDIO" \
  --source_subtitle "$INDEXTTS_SOURCE_SUBTITLE" \
  --regenerate_segments '[["00:00:02.416","00:00:06.444","\u0001[connect:课程门户首页\u0001]副屏组件，",1]]' \
  --srt "$INDEXTTS_TEST_DIR/candidate-connect-off.srt" \
  --json_subtitle "$INDEXTTS_TEST_DIR/candidate-connect-off.json" \
  --connect_processing off \
  --connect_debug_dir "$INDEXTTS_TEST_DIR/connect-off-debug"
```

预期 `selectedVersion` 始终为 `original`、`totalRemovedSamples` 为 `0`，目录中没有 `_processed.wav`。对比 `candidate-connect.mp3` 与 `candidate-connect-off.mp3`，记录标签内部连续性、字头字尾完整性和接缝听感。

## 8. 普通文本隔离验证

使用不含 `connect` 的相同讲稿生成另一份新输出。日志不应出现 `[connect]` 选择记录，也不应创建 `connect-debug` 目录。普通 segment 的随机生成次数保持一次。

## 9. 失败不发布验证

使用一个不存在的本地对齐模型目录和全新的输出路径：

```bash
uv run cli_v2.py \
  --fp16 \
  -v "$INDEXTTS_VOICE" \
  -o "$INDEXTTS_TEST_DIR/must-not-exist.mp3" \
  --source_audio "$INDEXTTS_SOURCE_AUDIO" \
  --source_subtitle "$INDEXTTS_SOURCE_SUBTITLE" \
  --regenerate_segments '[["00:00:02.416","00:00:06.444","\u0001[connect:课程门户首页\u0001]副屏组件，",1]]' \
  --srt "$INDEXTTS_TEST_DIR/must-not-exist.srt" \
  --json_subtitle "$INDEXTTS_TEST_DIR/must-not-exist.json" \
  --connect_aligner_model /nonexistent/fa-zh \
  --connect_debug_dir "$INDEXTTS_TEST_DIR/failure-debug"

test ! -e "$INDEXTTS_TEST_DIR/must-not-exist.mp3"
test ! -e "$INDEXTTS_TEST_DIR/must-not-exist.srt"
test ! -e "$INDEXTTS_TEST_DIR/must-not-exist.json"
test -f "$INDEXTTS_TEST_DIR/failure-debug/replacement_001/action_001/segment_001/selection.json"
```

预期：CLI 返回非零；三个正式输出都不存在；失败调试目录和 `selection.json` 保留。

## 10. 验收记录

记录以下内容后再上线：

- `uv sync --frozen` 结果。
- `fa-zh` 本地模型路径。
- 单元测试数量和结果。
- GPU 型号、显存峰值、单任务耗时。
- 三个候选原版/处理版的低能量停顿、对齐间隔、删除采样数及最终选择。
- A/B 听感结论。
- MP3 总时长、字幕数量和最后字幕结束时间。
