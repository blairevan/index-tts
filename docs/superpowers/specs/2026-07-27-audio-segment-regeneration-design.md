# IndexTTS2 音频片段重新生成设计

## 修订记录

| 日期 | 修订内容 |
|---|---|
| 2026-08-02 | 修正语速策略：替换项升级为四元组并携带 `speechSpeed`；IndexTTS 按片段分别合成，允许混用语速。 |
| 2026-07-27 | 初版设计。 |

## 1. 背景与目标

当已生成的 MP3 中少量语句效果不好时，允许用户指定多个原音频时间区间和新讲稿，仅重新合成这些片段，并与未修改的原音频重新拼接。系统同时读取原字幕，根据新片段的实际时长重建字幕时间轴。

设计目标：

- 支持一次替换多个不重叠的时间区间。
- 新片段使用 IndexTTS2 自然生成时长，不强制拉伸到原区间长度。
- 原 MP3 和原字幕只读，生成新 MP3 和新字幕。
- 支持现有 SRT 和 JSON subtitle 格式，两种输出使用同一条内部时间轴。
- 保持现有整段文本生成模式兼容。
- 不新增第三方依赖。

非目标：

- 不对新语音做强制时长匹配。
- 不自动推测有问题的语句。
- 不尝试将文本按音频中的任意切点拆成半句。
- 不就地修改原音频或原字幕。

## 2. CLI 接口

现有 `--text` 整段生成模式保持不变。新增局部重新生成模式：

```bash
python cli_v2.py \
  --source_audio original.mp3 \
  --source_subtitle original.srt \
  --regenerate_segments '[
    ["00:00:04.509", "00:00:06.655", "第一，具有相同的度；", 1.0],
    ["00:00:19.537", "00:00:21.899", "结果还是 n 度关系，", 1.0]
  ]' \
  --voice examples/sample_prompt.wav \
  --output repaired.mp3 \
  --srt repaired.srt \
  --json_subtitle repaired.json
```

新参数：

- `--source_audio`：原 MP3 路径。
- `--source_subtitle`：原 SRT 或当前 JSON subtitle 路径。
- `--regenerate_segments`：JSON 二维数组，每项为开始时间、结束时间、新讲稿、`speechSpeed`。

局部模式复用参数：

- `--voice`、`--emo`、`--alpha`、`--emo_text`、`--max_tokens`、`--markup_version` 仅影响新生成片段；`--max_char_len` 不得用于生成后拆分字幕时间。
- `--speed` 仅用于整段合成；局部模式每个片段使用自己的 `speechSpeed`。
- `--output` 指定新 MP3。
- `--srt` 和 `--json_subtitle` 沿用当前输出方式，可任选一种或同时输出。

参数解析后进行跨参数校验：`--text` 与局部模式互斥；局部模式中三个新参数必须同时存在。

## 3. 代码边界

### 3.1 `cli_v2.py`

只负责：

- CLI 参数声明与跨参数校验。
- 选择整段生成或局部重新生成模式。
- 初始化 IndexTTS2。
- 输出成功或失败摘要。

不将新的音频拼接细节继续堆入已超过 400 行的 CLI 文件。

### 3.2 `audio_segment_regenerator.py`

新模块负责：

- 时间字符串解析。
- SRT/JSON subtitle 读取与内部标准化。
- 替换项和字幕边界校验。
- 调用传入的 TTS 对象生成新片段。
- 波形重采样、声道对齐、切割和拼接。
- 新字幕时间轴重建。
- MP3、SRT 和 JSON 的临时生成与发布。

新函数、类和方法都添加英文 docstring 和明确类型，不使用 `any`、`@ts-ignore` 等类型绕过。

### 3.3 测试与文档

- `tests/test_audio_segment_regenerator.py`：新功能的单元与伪 TTS 集成测试。
- `docs/README_zh.md`：用户调用参数、示例、限制和服务器验证步骤。

## 4. 音频拼接算法

1. 完整解码原 MP3 为 PCM 波形。
2. 记录原音频采样率、声道数和总样本数。
3. 将毫秒时间转换为原音频样本下标，后续切割以样本数为准，避免累计浮点误差。
4. 对每个替换项单独调用 IndexTTS2。
5. 对新片段应用其 `speechSpeed`，然后重采样到原采样率并对齐声道数。
6. 对每个接缝两侧应用约 10ms 淡入淡出，不使用会改变时长的重叠交叉淡化。
7. 按“原保留段、新片段、原保留段”的顺序拼接。
8. 将完整 PCM 重新编码为新 MP3。

新总时长为：

```text
原总时长 - 被替换区间总时长 + 新片段总时长
```

新生成片段不强制匹配原时长，后续音频随拼接结果自然前移或后移。

## 5. 字幕重建算法

SRT 和 JSON 读入后统一为：

```python
{
    "start": 4.509,
    "end": 6.655,
    "text": "第一，具有相同的度。",
}
```

每个替换区间必须完整覆盖一条或多条连续原字幕：

- 开始时间与首条被覆盖字幕的开始时间一致。
- 结束时间与末条被覆盖字幕的结束时间一致。
- 比较允许 10ms 误差。
- 部分覆盖某条字幕时拒绝执行，不猜测如何拆分文字。

对每个替换项：

1. 删除区间内原字幕。
2. 使用现有 `clean_text_for_subtitles()` 清理新讲稿的 Markup。
3. 新建一条字幕，开始时间为替换区间在新时间轴上的位置，结束时间为开始时间加新 WAV 实际时长。
4. 后续原字幕加上累计时间偏移。

任何模式都不得在生成后按标点、字符数或 `max_char_len` 拆分时间。需要多条字幕时，必须在生成前拆成强制 segments，通过同一次推理取得各自真实时间戳，或使用强制对齐器的真实时间戳。

```text
本次时间差 = 新片段时长 - 原区间时长
累计偏移 = 之前所有替换项的时间差之和
```

SRT 重新连续编号。JSON 重新计算 `audio_file`、`sample_rate`、`total_seconds` 和 `sentences`。

## 6. 校验和错误处理

调用 TTS 前完成全部可静态校验：

- 输入音频、字幕、音色文件存在且可读。
- 字幕扩展名与内容结构可支持。
- `--regenerate_segments` 是合法 JSON，每项恰好有四个元素，讲稿非空且 `speechSpeed` 为正有限数值。
- 每个片段的 `speechSpeed` 是正有限数值，并在对应 TTS 调用中使用。
- 时间格式固定为 `HH:MM:SS.mmm`，开始小于结束。
- 替换项按开始时间严格升序且不重叠。
- 区间不超出原音频。
- 替换区间完整对齐原字幕边界。
- 输入路径与对应输出路径不同。
- 输出目标不存在；局部模式首版不覆盖旧结果。

错误信息包含替换项序号、实际时间和期望条件。

## 7. 输出安全

1. 使用临时目录生成所有新片段、拼接音频和字幕。
2. 生成后重新读取 MP3，验证可解码、样本率和总时长。
3. 所有产物验证成功后才移动到用户指定路径。
4. 发布中途失败时，只删除本次已发布且原本不存在的新文件。
5. 任何失败都不修改原 MP3 或原字幕。

## 8. 风险与取舍

- MP3 必须先解码再整体重新编码，未修改区域也会经历一次有损编码。
- 采用 PCM 样本级切割，不采用 MP3 帧级直接截取，以时间精度优先。
- 10ms 淡入淡出可以降低硬切爆音，但无法消除不同情绪、底噪或语调导致的接缝差异。
- 如果当前 `torchaudio` 后端不支持 MP3 编码，明确失败，不静默输出 WAV，也不自动安装依赖。
- 音频总时长以重新解码后的实际帧数复核；字幕切点以拼接前 PCM 时间轴为准。

## 9. 测试设计

### 9.1 不需要 GPU 的单元测试

`tests/test_audio_segment_regenerator.py` 使用伪 TTS 对象和短波形，覆盖：

- 时间字符串解析与格式化。
- SRT 和 JSON subtitle 读取与标准化。
- 单个新片段变长后的字幕后移。
- 单个新片段变短后的字幕前移。
- 多个替换项的累计偏移。
- 一个区间覆盖多条字幕。
- 新讲稿的 Markup 清理与单条精确时长字幕。
- 采样率和声道数不同时的波形对齐。
- 时间乱序、重叠、越界和部分覆盖字幕。
- 输入输出路径冲突。
- 生成或编码失败时不发布正式输出。
- SRT 和 JSON 使用同一时间轴。
- 现有整段生成模式的参数回归。

由于当前本地环境无法完成项目测试，实施时只准备命令并进行有限的文本级检查；不声称本地测试已通过。

### 9.2 服务器自动测试命令

在服务器项目根目录执行：

```bash
uv run python -m unittest tests.test_audio_segment_regenerator.ParserTests tests.test_audio_segment_regenerator.TimelineTests tests.test_audio_segment_regenerator.CliModeTests tests.test_audio_segment_regenerator.PathValidationTests -v
uv run python -m unittest tests.test_audio_segment_regenerator.AudioRegenerationTests -v
uv run python -m py_compile cli_v2.py audio_segment_regenerator.py tests/test_audio_segment_regenerator.py
```

实施时需再检查仓库是否存在可用的 lint/format 配置；未发现时不虚构检查命令。

### 9.3 服务器 GPU 手工烟测

准备：

- 一个可用的原 MP3。
- 与音频匹配的 SRT 或 JSON subtitle。
- 一个可用的音色 WAV。
- 至少两个完整对齐字幕边界的替换区间。

执行：

```bash
python cli_v2.py \
  --source_audio /data/index-tts/original.mp3 \
  --source_subtitle /data/index-tts/original.srt \
  --regenerate_segments '[["00:00:04.509","00:00:06.655","第一，具有相同的度；",1.0],["00:00:19.537","00:00:21.899","结果还是 n 度关系，",1.0]]' \
  --voice examples/sample_prompt.wav \
  --output /data/index-tts/repaired.mp3 \
  --srt /data/index-tts/repaired.srt \
  --json_subtitle /data/index-tts/repaired.json \
  --fp16
```

手工检查：

1. 原 MP3 和原字幕的修改时间与哈希未变。
2. 新 MP3 可完整播放，指定区间语句已替换。
3. 未指定区间内容保留，无重复、丢字或顺序错乱。
4. 两个拼接点没有明显爆音；记录是否存在可感知的底噪或语调差异。
5. 第一个替换后的字幕已按时长差移动。
6. 第二个替换后的字幕已按累计时长差移动。
7. SRT 和 JSON 的句子文本、开始时间、结束时间一致。
8. JSON `audio_file`、`sample_rate`、`total_seconds` 与新 MP3 一致。
9. 新 MP3 最后一条字幕未超出音频总时长。

失败用例：

- 传入重叠区间，确认在模型初始化或推理前失败。
- 传入只覆盖半条字幕的区间，确认错误中显示原字幕边界。
- 将输出路径设为原输入路径，确认原文件未变。
- 预先创建输出目标，确认命令拒绝覆盖。

## 10. 实施验收标准

- 现有 `--text` 生成模式的参数和主流行为不变。
- 一次命令可替换至少两个非重叠区间。
- 新片段不强制匹配原时长，后续音频和字幕按累计时间差正确移动。
- 输入音频和字幕永不被修改。
- 无效区间在 GPU 推理前失败。
- 中途失败时不留下不完整的正式输出。
- 服务器测试命令、GPU 烟测命令、预期结果和手工检查项被记录在 `docs/README_zh.md`。

## 11. 实施影响文件

- 修改 `cli_v2.py`。
- 新增 `audio_segment_regenerator.py`。
- 新增 `tests/test_audio_segment_regenerator.py`。
- 更新 `docs/README_zh.md`。

本设计文档不作为功能实施，不包含代码变更。按项目协作约定，所有文件保留在工作树，未经用户明确要求不提交 Git。
