# IndexTTS `connect` 保守波形处理实施总结

## 修订记录

| 日期 | 修订内容 |
|---|---|
| 2026-08-02 | 初版：汇总 Best-of-3、保守低能量处理、二次对齐、回退、字幕时间轴和服务器验收方案。 |

## 1. 问题与最终结论

仅删除 `[connect:文字]` 标签不会改变 IndexTTS 的声学输出。单纯从三个候选中选择字间隔较小的一条，也可能因为三个候选韵律相近而听不出明显差异。

最终方案不是拆字合成，也不是压缩整句，而是：

1. 保留完整句子作为一次 IndexTTS 上下文。
2. 含 `connect` 的模型 segment 生成三个完整候选。
3. 对三个候选分别进行字级强制对齐和质量检查。
4. 只在标签内部相邻字符边界的安全低能量区域尝试缩短停顿。
5. 处理版重新强制对齐并再次进行质量检查。
6. 原版和安全的处理版共同参与稳定排序。
7. 任何处理风险都回退对应原版；只有三个原版全部不合格时任务失败。
8. 最终音频和字幕时间轴使用选中波形的真实采样数。

该方案的目标是提高连续发音的可感知效果，同时优先保护字头、字尾、尾韵和无声辅音。

## 2. 完整处理流程

```text
解析 Markup 并保留 connect 字符范围
  -> 生成三个完整句子候选
  -> 保存 candidate_NNN_original.wav
  -> 原版 fa-zh 字级强制对齐
  -> 原版完整性和音频质量校验
  -> 构造 connect 标签内部相邻字符边界
  -> 短窗 RMS 自适应低能量检测
  -> 保护切割、零交叉点和等功率淡化
  -> 保存 candidate_NNN_processed.wav
  -> 处理版重新 fa-zh 强制对齐
  -> 处理版完整性和音频质量复检
  -> 原版与合格处理版共同评分
  -> 选择最终波形
  -> 按真实采样数生成音频和字幕时间轴
```

没有 `connect` 的 segment 保持单候选路径，不构造 FunASR 对齐器，也不执行波形分析。

## 3. 保守处理规则

### 3.1 处理范围

`[connect:课程门户首页]副屏组件` 只处理“课程门户首页”内部的五个相邻字符边界：

```text
课|程  程|门  门|户  户|首  首|页
```

不处理“页|副”边界，也不修改标签外的停顿。

每个边界使用强制对齐时间戳确定搜索范围：

```text
search_start = left.end_ms + boundary_guard_ms
search_end = right.start_ms - boundary_guard_ms
```

保护区重叠时直接跳过，记录 `protected_region_overlap`。

### 3.2 默认参数

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `frame_ms` | `5ms` | 短窗 RMS 分析窗 |
| `hop_ms` | `2.5ms` | RMS 分析步长 |
| `boundary_guard_ms` | `20ms` | 左右字符发音保护区 |
| `minimum_low_energy_ms` | `30ms` | 最短连续低能量时长 |
| `residual_gap_ms` | `20ms` | 低能量区至少保留的时长 |
| `maximum_shorten_ms` | `120ms` | 单字符边界最大总缩短量 |
| `crossfade_ms` | `8ms` | 等功率交叉淡化长度 |
| `relative_drop_db` | `18dB` | 相对局部语音基线的能量下降量 |
| `absolute_ceiling_dbfs` | `-40dBFS` | 低能量绝对上限 |
| `zero_crossing_search_ms` | `3ms` | 切点附近零交叉搜索范围 |

`120ms` 是上限，不是固定删除量。没有足够长且足够低能量的安全区域时不修改波形。

### 3.3 自适应低能量判断

分析波形统一转换为单声道归一化视图，但实际编辑保留原声道数、数据范围和设备。

局部参考能量来自左字符结束前 `80ms` 和右字符开始后 `80ms` 的有效有声样本。帧同时满足以下两个条件才算低能量：

```text
frame_dbfs <= local_reference_dbfs - 18dB
frame_dbfs <= -40dBFS
```

只使用搜索区间内最长的连续低能量序列。参考区没有有效语音、连续低能量不足 `30ms` 或保护区重叠时，保留原波形并记录具体跳过原因。

### 3.4 安全切割

切割遵守以下约束：

- 至少保留 `20ms` 低能量区。
- 总缩短量包含交叉淡化重叠造成的时间缩短。
- 切点在目标位置前后 `3ms` 内优先选择符号变化点，否则选择绝对幅值最小点。
- 左右肩部采用 `cos/sin` 等功率淡化。
- 多个字符边界按原始坐标从右向左处理，避免前一次删除破坏后续边界坐标。
- 处理后波形必须为有限值，且峰值不得高于原波形允许范围。
- `input_frames - output_frames` 必须严格等于 `total_removed_samples`。

任一不变量不成立时，当前处理版无效，继续保留原版。

## 4. 原版、处理版和回退规则

每个候选最多存在两个版本：

- `original`：IndexTTS 直接生成的原始候选。
- `processed`：至少成功删除一个安全低能量区，并通过二次对齐和复检的候选。

回退规则：

1. 原版对齐或质量不合格：淘汰整个候选，不尝试处理。
2. 原版合格但没有安全编辑区：只保留原版。
3. 波形处理异常或采样数不一致：只保留原版。
4. 处理版二次对齐失败：只保留原版。
5. 处理版出现削波、静音、时长/RMS 离群或对齐不完整：只保留原版。
6. 处理版完全合格：原版和处理版都参加最终选择。
7. 只有三个原版全部不合格时，当前 segment 才失败并禁止发布正式输出。

时长和 RMS 离群基线只由三个原版计算，处理版不能通过改变总体分布降低自身验收标准。

## 5. 稳定选择顺序

所有合格版本按以下顺序从小到大排序：

1. 最大连续低能量停顿。
2. 连续低能量停顿总和。
3. 强制对齐得到的最大感知字间隔。
4. 强制对齐字间隔总和。
5. 删除时长。
6. 候选序号。
7. 完全同分时优先原版。

`--connect_max_gap_ms` 默认不设置。强制对齐 token 间隔默认用于相对排序；只有业务已用真实样本标定阈值时，才建议将其作为硬 SLA。

## 6. CLI 契约

默认开启保守处理：

```bash
--connect_candidates 3 \
--connect_processing conservative \
--connect_max_shorten_ms 120 \
--connect_aligner_device cpu
```

如需保留 Best-of-3、完全关闭波形编辑：

```bash
--connect_processing off
```

`off` 不会关闭 `connect` 候选择优和强制对齐，只是不产生处理版。

局部重合成时，每个 `regenerate_segments` 项继续使用自己的 `speechSpeed`。不同替换片段可以使用不同语速，候选择优和处理均按片段独立执行。

## 7. 字幕与最终音频时间轴

波形处理可能改变替换片段自然时长，因此不能沿用原区间时长，也不能按字符比例估算字幕。

时间轴规则：

1. IndexTTS 返回每个预拆模型 segment 的真实时长。
2. `connect` 选择结束后，以 `selection.waveform.shape[-1] / sample_rate` 作为该 segment 最终时长。
3. 一个局部替换区间仍对应一条替换字幕，覆盖该替换 WAV 的完整实际时长。
4. 后续原字幕按所有已完成替换的累计时长差统一移动。
5. SRT、JSON 和最终 MP3 使用同一条重建时间轴。
6. `max_char_len` 只参与生成前语义单元划分，任何阶段都不得按它对已有模型时间戳二次拆分。
7. `boundary_silence` 不得加入单个候选或局部替换片段。正常整段合成只在最终输出边界使用；局部重合成传入 `0`，保留源音频已有首尾并避免把额外静音计入替换时长。

因此，选择 processed 版本后缩短的采样数会自然反映到替换字幕结束时间和所有后续字幕偏移中。

## 8. 调试产物

每个 `connect` segment 使用独立目录：

```text
<connect_debug_dir>/
  replacement_001/
    action_001/
      segment_001/
        candidate_001_original.wav
        candidate_001_original_alignment.json
        candidate_001_processed.wav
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

`candidate_NNN_processed.wav` 及其对齐 JSON 仅在实际删除了采样时存在。

`selection.json` 至少记录：

- `processingOptions`。
- `selectedCandidateIndex`。
- `selectedVersion`。
- `totalRemovedSamples`。
- 每个版本的音频质量、对齐间隔和低能量停顿评分。
- 处理或二次校验的回退原因。

`candidate_NNN_edits.json` 记录每个标签内部字符边界的搜索区间、低能量区间、删除采样数、淡化长度、是否处理和跳过原因。

## 9. 代码映射

- `connect_markup.py`：解析 Markup、清理合成/字幕文本、保存精确 `connect` 字符范围。
- `connect_candidate_selector.py`：规范强制对齐时间戳、映射合成字符偏移、构造内部边界、执行纯质量评分。
- `connect_waveform_processor.py`：短窗能量分析、保护切割、零交叉、等功率淡化和波形不变量检查。
- `connect_candidate_pipeline.py`：原版/处理版运行时编排、二次对齐、回退、最终排序和调试证据。
- `indextts/infer_v2.py`：生成三个完整候选，并把选中波形的真实采样数写入现有时间轴。
- `cli_v2.py`：CLI 参数、片段级语速和普通/局部重合成接入。
- `audio_segment_regenerator.py`：按自然时长拼回整轨并重建字幕累计偏移。

## 10. 本地与服务器验收

服务器上无需 GPU 的预检查：

```bash
cd /root/digital_human/index-tts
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

GPU、FunASR 实际模型、A/B 听感、字幕末尾和正式输出检查，执行 [connect_continuous_speech_server_test_zh.md](connect_continuous_speech_server_test_zh.md) 中的完整命令。

上线前至少确认：

- conservative 和 off 两份输出均可正常生成。
- 逐一试听所有 original 和存在的 processed WAV。
- processed 不出现削字、重复尾音、爆音或音量抬升。
- `selectedVersion=processed` 时 `totalRemovedSamples > 0`。
- 最后一条字幕结束时间不超过最终 MP3 总时长。
- 一个替换区间仍只生成一条替换字幕。
- 不同替换片段的 `speechSpeed` 独立生效。
- 原音频和原字幕文件哈希不变。

## 11. 当前验证状态

本地已通过全部单元测试、Python 编译检查、`pycodestyle`、`uv lock --check` 和 CLI 参数检查。本地没有 GPU，因此最终模型生成效果、FunASR 真实对齐和人工听感必须在服务器完成。
