# IndexTTS `connect` 连续发音候选择优设计

> 2026-08-02 修订：本文保留原始 Best-of-3 设计背景。默认运行路径已增加处理版候选，详细规则以 [connect 保守波形处理设计](2026-08-02-connect-conservative-waveform-processing-design.md) 为准；传入 `--connect_processing off` 时仍执行本文的原版候选择优路径。

## 1. 目标

让 `connect` 标签对标签内部文本产生可验证的声学效果。

示例：

```text
[connect:课程门户首页]副屏组件
```

只要求“课程门户首页”内部连续自然发音，不约束“首页”和“副屏组件”之间的停顿。

实现必须同时满足：

- 保留完整句子的说话人、情绪和语义上下文。
- 不按字符比例估算字幕时间。
- 不通过无对齐信息的静音裁剪修改波形。
- 不改变无 `connect` 任务的生成行为。
- 与 `speed`、片段级 `speechSpeed`、`pause`、发音设置和替换发音兼容。

## 2. 非目标

- 不训练或微调 IndexTTS 模型。
- 不对普通文本自动推断连读范围。
- 不把 `connect` 自动扩展到标签外文字。
- 不在候选全部不合格时静默降级。
- 不对生成后音频执行无音素边界保护的静音压缩。

## 3. Markup 语义

### 3.1 结构化数据

Markup 解析后保留原始文本、实际合成文本、字幕显示文本和连接范围：

```python
@dataclass(frozen=True)
class ConnectSpan:
    """Represent one synthesis-text range that must sound continuous."""

    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class ForcedSegment:
    """Represent one caller-defined IndexTTS segment and its constraints."""

    synthesis_text: str
    subtitle_text: str
    connect_spans: tuple[ConnectSpan, ...]
```

`start_char` 包含，`end_char` 不包含；偏移基于 `synthesis_text`，因为强制对齐必须使用实际朗读文本。

### 3.2 校验

每个 `connect` 必须满足：

- 清理后至少包含两个 CJK 字符（首版范围为 `U+3400` 到 `U+9FFF`）。
- 不包含 `pause`。
- 不包含句号、问号、感叹号、分号或换行。
- 不与发音设置、替换发音或另一个 `connect` 交叉、嵌套。
- 标签清理后能唯一映射到 `synthesis_text`。

无效标签在首次 TTS 推理前失败。

## 4. 推理架构

完整文稿仍通过一次 IndexTTS 推理共享说话人和情绪条件。调用方把预拆字幕作为强制 segments 传入。

```text
完整文稿
  -> 统一说话人和情绪条件
  -> 遍历 ForcedSegment
       -> 无 connect：生成 1 个候选
       -> 有 connect：生成 3 个候选
            -> fa-zh 字级强制对齐
            -> 完整性与音频质量校验
            -> connect 内停顿评分
            -> 选择最佳候选
  -> IndexTTS 原有 segment 间隔和拼接
  -> 真实 segment 时间戳
  -> MP3、SRT、JSON
```

普通 segment 不导入 FunASR、不创建候选调试目录，也不改变现有生成次数。

## 5. 候选生成

- 默认候选数为 `3`。
- 三个候选使用同一说话人、情绪和完整句子上下文。
- 候选只在当前含 `connect` 的强制 segment 内重复生成。
- 其他强制 segment 只生成一次。
- 候选保持模型原始波形，不执行静音压缩。
- 同一 segment 包含多个 `connect` 时，一个候选必须同时满足全部范围。

候选数允许配置为 `1` 到 `5`，默认值仍为 `3`。

## 6. 强制对齐

### 6.1 依赖

- Python 包固定为 `funasr==1.3.22`。
- 对齐模型使用 FunASR `fa-zh`。
- 对齐默认在 CPU 运行。
- FunASR 只在首次处理 `connect` 时延迟导入。
- 模型在部署阶段提前下载到服务器缓存，任务运行时禁止临时联网。
- 部署前单独检查 `fa-zh` 模型权重许可证。

### 6.2 输入输出

对齐输入：

- 候选 WAV。
- `ForcedSegment.synthesis_text`。

对齐输出标准化为：

```python
@dataclass(frozen=True)
class CharacterTimestamp:
    """Represent one aligned synthesis character in milliseconds."""

    text: str
    start_ms: int
    end_ms: int
```

对齐结果必须覆盖实际合成文本中的全部可发音字符。标点和空白在映射前使用统一规则排除。

对齐文本先经过与 IndexTTS 相同的中文规范化，并建立“原始合成文本字符偏移 -> 规范化对齐字符偏移”映射。`connect` 范围只接受能够一一映射的 CJK 字符；英文、数字和跨 Markup 的连读不在首版范围内。

## 7. 候选校验与评分

### 7.1 默认参数

```text
connect_candidates = 3
connect_max_gap_ms = null  # optional calibrated SLA
connect_duration_outlier_ratio = 0.20
connect_max_clipped_sample_ratio = 0.001
connect_max_rms_deviation_db = 6.0
connect_aligner_device = cpu
connect_aligner_model = fa-zh
```

### 7.2 硬校验

候选必须同时满足：

1. 对齐字符数量与标准化合成文本一致。
2. 每个字符都有合法、递增且不重叠的时间区间。
3. 每个 `connect` 内的字符都能唯一映射。
4. WAV 非空，不含 NaN 或无穷值。
5. WAV 峰值低于 `1e-4` 或 RMS 低于 `1e-5` 时视为空音频。
6. 绝对幅值大于等于 `0.999` 的采样比例不得超过 `0.1%`。
7. 候选 RMS 与本次全部候选 RMS 中位数的偏差不得超过 `6dB`。
8. 候选总时长与本次全部候选时长中位数偏差不超过 `20%`。
9. 显式配置 `connect_max_gap_ms` 时，按最终语速折算后的内部最大字间停顿不超过该业务标定值；默认不执行绝对间隔硬拒绝。

语速折算：

```text
perceived_gap_ms = aligned_gap_ms / speech_speed
```

### 7.3 排序

合格候选按以下稳定顺序升序选择：

1. 所有 `connect` 的最大感知停顿。
2. 所有 `connect` 的感知停顿总和。
3. 与候选时长中位数的绝对偏差。
4. 候选序号。

不使用 FunASR 未稳定公开的逐字置信度字段。

## 8. 字幕与时间轴

- 选中候选的实际采样数决定该 segment 时长。
- IndexTTS 原有 segment 间隔参与后续 segment 的真实开始时间。
- `speed` 或 `speechSpeed` 使用实际变速后音频时长比例更新时间轴。
- 正常生成字幕与强制 segments 一一对应。
- 局部重合成每个 `regenerate_segments` 项仍只生成一条替换字幕。
- 生成后禁止按标点、字符数或 `max_char_len` 二次拆分字幕时间。

## 9. 与现有功能的隔离

| 功能 | 行为 |
|---|---|
| 无 `connect` 的普通生成 | 完全沿用现有单候选路径 |
| `speed` | 保留，并参与感知停顿折算 |
| 片段级 `speechSpeed` | 保留，并参与当前替换片段评分 |
| `pause` | 保留；禁止嵌套在 `connect` 内 |
| 发音设置 | 合成使用拼音，对齐使用实际合成文本 |
| 替换发音 | 合成和对齐使用替换词，字幕显示原文 |
| 字幕数量 | 不因候选数量变化 |
| 字幕时间 | 使用选中候选和最终音频的真实时长 |

## 10. 模块边界

### 10.1 `cli_v2.py`

- 解析 Markup 为 `ForcedSegment`。
- 保留合成文本和字幕文本映射。
- 传递候选参数、语速和调试目录。
- 不包含 FunASR 具体实现。

### 10.2 `indextts/infer_v2.py`

- 在现有强制 segments 循环中区分普通和 `connect` segment。
- 复用现有单 segment 波形生成逻辑。
- 把含 `connect` 的候选交给选择器。
- 使用选中波形参与原有间隔插入、拼接和时间戳生成。

### 10.3 `connect_candidate_selector.py`

- 延迟加载 FunASR。
- 保存临时候选 WAV。
- 执行 `fa-zh` 对齐。
- 标准化字级时间戳。
- 校验并评分候选。
- 输出选择结果和调试数据。

该模块不得导入或初始化 IndexTTS。

## 11. 调试产物

存在 `connect` 时，默认目录：

```text
<output_stem>_connect_debug/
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

`candidate_NNN_processed.wav` 和对应对齐 JSON 只在实际删除了安全低能量采样时产生。

`selection.json` 记录：

- 原始 Markup 文本。
- 实际合成文本和字幕显示文本。
- 每个 `connect` 的字符范围。
- 每个候选的字级时间戳。
- 原始与语速折算后的字间停顿。
- 硬校验结果和淘汰原因。
- 最终选中候选。

## 12. 错误处理与原子发布

- FunASR 包缺失、模型缺失、离线加载失败时明确失败。
- 对齐结果格式异常或无法完整映射时明确失败。
- 三个候选全部不合格时整个任务失败。
- 不回退到无效 `connect`，不自动修改波形。
- 正式 MP3、SRT、JSON 在全部成功前不发布。
- 失败时保留 `connect` 调试目录。
- 现有输入文件和已存在输出文件保护规则保持不变。

## 13. 测试与验收

### 13.1 本地无 GPU 测试

- 新旧 Markup 的 `connect` 范围解析。
- 多个不重叠 `connect`。
- 单字符、嵌套、交叉、标点和 `pause` 非法输入。
- 发音设置、替换发音与显示文本映射。
- 无 `connect` 时不导入 FunASR且只生成一个候选。
- 三候选完整性、时长和停顿评分。
- `speechSpeed` 感知停顿折算。
- 稳定候选排序。
- 三候选全部失败时不发布正式输出。
- 调试 JSON 格式和必需字段。

### 13.2 服务器依赖测试

- `funasr==1.3.22` 与当前 Python、PyTorch 2.8 环境可共存。
- `fa-zh` 能从本地缓存离线加载。
- 已知中文 WAV 与文稿能生成完整字级时间戳。
- CPU 对齐不引发 IndexTTS GPU OOM。

### 13.3 GPU 与听感验收

- 普通文本输出与修改前路径一致。
- 含 `connect` 的 segment 生成三个候选。
- `[connect:课程门户首页]副屏组件` 只约束标签内部。
- 选中候选标签内部无可感知停顿。
- 标签外韵律保持自然。
- 字幕数量、文本和时间轴正确。
- 正常生成与局部重合成均通过。

## 14. 修订记录

| 日期 | 内容 |
|---|---|
| 2026-08-02 | 服务器反馈修订：`fa-zh` token 区间差值包含对齐偏移和发音过渡，默认仅用于候选相对排序；硬间隔阈值改为显式、业务标定的可选 SLA。 |
| 2026-08-02 | 实施修订：对齐文稿使用空格分隔 CJK token，并保留对齐 token 到实际合成字符的映射，以兼容 `connect` 外的发音设置。 |
| 2026-08-02 | 初版：Best-of-3、FunASR `fa-zh` 强制对齐、严格失败和功能隔离。 |
