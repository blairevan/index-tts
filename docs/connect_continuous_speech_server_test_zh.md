# IndexTTS `connect` 连续发音服务器验收

最终实施方案总览见 [connect_conservative_waveform_processing_implementation_zh.md](connect_conservative_waveform_processing_implementation_zh.md)。

## 修订记录

| 日期 | 修订内容 |
|---|---|
| 2026-12-16 23:50:29 +08:00 | 更新文本情感、单次 MP3 编码或发布验证相关说明。 |
| 2026-12-16 23:25:48 +08:00 | 更新 2.5 断网测试、证据复查、单句及多句局部调用，移除过期参数。 |
| 2026-08-02 | 增加默认保守波形处理、处理后二次对齐、原版回退、`off` A/B 和真实采样数时间轴验收。 |

## 1. 验收目标

确认以下行为同时成立：

- 无 `connect` 的 segment 仍只生成一个候选，不加载 FunASR。
- 含 `connect` 的 segment 默认生成三个候选。
- 三个候选分别尝试保守低能量处理，处理版必须重新对齐和复检。
- 处理不安全或处理后校验失败时保留对应原版，不因一次编辑失败终止任务。
- 每个局部替换独立使用自己的 `speechSpeed` 评分。
- 选中候选的实际采样数参与音频拼接和字幕累计偏移。
- 单句替换可以传字符串。多句替换推荐传字符串数组，条数须匹配所覆盖字幕，记录 `regeneration_groups` 中的实际对齐方法。
- FunASR 对齐全部失败或候选全部不合格时命令返回非零，正式 MP3、SRT、JSON 不发布。

## 2. 准备隔离版本目录

在独立目录内按 `uv.lock` 准备 Python 3.10 环境。生产调用根目录 `cli_v2.py`。源码基于上游 `d9e41aac89fd00b3d71497fddb287b7f24613712`，模型来自 `IndexTeam/IndexTTS-2.5` 的 `c39ce5ba981572cb187443877ff559dfb246ce63`。不要覆盖旧版目录。

- `checkpoints/` 下放匹配的 `config.yaml`、GPT、S2Mel、矩阵、统计量、`codec.pth` 和 `multilingual_zh_ja_yue_char_del.tiktoken`。文本情感测试另需配置指定的 QwenEmotion 目录。
- `checkpoints/hf_cache/` 下放 `campplus_cn_common.bin`、`bigvgan/` 和 `w2v-bert-2.0/`。核对发布清单中的文件大小和 SHA-256。完整文件名见 `indextts/assets_v2_5.py`。
- 根据 `configs/runtime.yaml.sample` 准备独立的 `configs/runtime.yaml`。缓存、FunASR 的 `fa-zh` v2.0.4、WhisperX 运行时及中文模型均指向本地实际路径。缺件应终止测试。配置和模型均不提交。
- `--fp16` 选择 GPT 的 CUDA FP16。不传时用 FP32。保留默认关闭编译。启动日志需出现 `IndexTTS 2.5` 和实际精度。

```bash
uv lock --check --offline
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v
```

## 3. 端到端离线测试

在可使用网络命名空间的隔离 Linux 环境运行。参考音频目录包含经授权的 `voice_01.wav` 和 `voice_02.wav`。输出目录须为新路径。脚本通过 CLI 验证两种音色、标记、候选、变速、全文与局部编辑、无效请求，保存命令、日志、音频、字幕和校验值。

```bash
: "${VOICE_DIR:?缺少音色目录}" "${OUT:?缺少新输出目录}"
unshare -n .venv/bin/python -B -u tools/validate_tts_upgrade.py --voice-dir "$VOICE_DIR" --output-dir "$OUT"
unshare -n .venv/bin/python -B tools/validate_tts_upgrade.py --recheck "$OUT" --cases A01,A02,A03,A04,A05,A06,A07,A08,A09
```

复查需使用原环境的 torchaudio 和 MP3 编码器，并保留 `audio_debug_segments/replacement_*.wav`。工具按原始 MP3、请求区间、替换 WAV、实际交叠量独立重建三种 A07 输出，逐字节核对整条 MP3。更换编码器或重新压缩会导致字节对比失败。

核对 `results.json` 中的实际对齐方式。加权估时不计入 WhisperX 成功。独立复查还要试听数字、读音和尾音，验证缺件、写入失败与整版恢复。历史编辑选择整条时传完整 `--text`，选择局部时用原 MP3 和 SRT 或 JSON。两者均不读取来源版本。

## 4. 局部替换 GPU 验收

先设置当前服务器上的真实输入路径，并保证所有输出路径不存在：

```bash
: "${INDEXTTS_VOICE:?缺少授权音色}" "${INDEXTTS_SOURCE_AUDIO:?缺少 MP3}" "${INDEXTTS_SOURCE_SUBTITLE:?缺少字幕}"
INDEXTTS_TEST_DIR="$(mktemp -d)"
export INDEXTTS_TEST_DIR
```

以下三处示例的起止时间必须替换为输入字幕中同一句的实际边界。执行带 `connect` 的局部替换。JSON 中的 `\u0001` 会由 `json.loads` 还原为新版 Markup 控制字符：

```bash
.venv/bin/python cli_v2.py \
  --fp16 \
  -v "$INDEXTTS_VOICE" \
  -o "$INDEXTTS_TEST_DIR/candidate-connect.mp3" \
  --source_audio "$INDEXTTS_SOURCE_AUDIO" \
  --source_subtitle "$INDEXTTS_SOURCE_SUBTITLE" \
  --regenerate_segments '[["00:00:02.416","00:00:06.444","\u0001[connect:课程门户首页\u0001]副屏组件，",1]]' \
  --srt "$INDEXTTS_TEST_DIR/candidate-connect.srt" \
  --json_subtitle "$INDEXTTS_TEST_DIR/candidate-connect.json" \
  --max_char_len 40 \
  --leading_silence 0 --trailing_silence 0 \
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
.venv/bin/python - <<'PY'
import json
import os
from pathlib import Path

path = Path(os.environ["INDEXTTS_TEST_DIR"]) / Path("connect-debug/replacement_001/action_001/segment_001/selection.json")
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
.venv/bin/python - <<'PY'
import json
import os
import torchaudio
from pathlib import Path

audio = Path(os.environ["INDEXTTS_TEST_DIR"]) / Path("candidate-connect.mp3")
subtitle = Path(os.environ["INDEXTTS_TEST_DIR"]) / Path("candidate-connect.json")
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
.venv/bin/python cli_v2.py \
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

使用一个不存在的本地对齐模型目录和全新的输出路径，检查失败时的文件保护。

```bash
if .venv/bin/python cli_v2.py \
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
then
  echo "预期命令失败，但实际成功" >&2
  exit 1
fi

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
