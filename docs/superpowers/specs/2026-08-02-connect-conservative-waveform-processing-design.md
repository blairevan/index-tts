# IndexTTS `connect` 保守波形处理设计

## 修订记录

| 日期 | 修订内容 |
|---|---|
| 2026-08-02 | 按实施结果明确拆分纯评分与运行时编排模块，并补充 original/processed 调试文件命名。 |

## 1. 背景

当前 `connect` 实现对含标记的强制 segment 生成三个 IndexTTS 候选，使用 FunASR `fa-zh` 取得字符时间戳，再按标签内部 token 间隔选择候选。该方案不会修改波形，因此当三个候选韵律相近时，`connect` 的听感差异可能不明显。

此外，`fa-zh` 的 token 区间差值包含强制对齐偏移、无声辅音和发音过渡，不能直接等同于可听静音。未经业务音频标定的绝对 token 间隔不应作为默认硬拒绝条件。

## 2. 目标

在保留完整句子说话人、情绪和语义上下文的前提下，使 `connect` 标签内部的可听低能量停顿稳定缩短，同时满足：

- 只处理标签内部相邻 CJK 字符的边界。
- 不删除有声帧，不执行整段时间拉伸。
- 保护左字尾韵和右字起音。
- 处理失败时回退到原始候选。
- 处理后重新强制对齐和质量校验。
- 最终字幕使用处理后真实样本数，不做字符比例估算。
- 无 `connect` 的任务完全保持现有单候选路径。

## 3. 非目标

- 不训练、微调或修改 IndexTTS 模型权重。
- 不修改标签外的停顿或自动推断连读范围。
- 不压缩有声明语义的 `pause`。
- 不保证所有文本都必须删除固定时长。
- 不把 FunASR token 间隔直接当作静音时长。
- 不改变一个局部替换请求对应一条替换字幕的契约。

## 4. 推荐架构

对每个含 `connect` 的强制 segment：

```text
生成三个原始候选
  -> 原始候选字级强制对齐
  -> 原始音频质量校验
  -> 定位每个 connect 内的相邻字符边界
  -> 短窗 RMS 低能量分析
  -> 保守删除区间中央的低能量样本
  -> 零交叉点附近等功率交叉淡化
  -> 处理后重新强制对齐
  -> 处理后音频质量校验
  -> 原始与处理版本共同评分
  -> 选择最终波形
  -> 使用真实样本数进入现有拼接和字幕时间轴
```

三个候选都进行保守处理，再进行最终选择。这样不会因为第一次 token 间隔评分选择了不适合编辑的候选而降低成功率。

## 5. 模块边界

### 5.1 `connect_waveform_processor.py`

新增独立模块，负责：

- 短窗 RMS 和 dBFS 计算。
- 自适应低能量阈值。
- 保护区和可删除区间计算。
- 零交叉点选择。
- 等功率交叉淡化。
- 多边界从后向前处理。
- 编辑记录和波形不变量校验。

该模块不导入 IndexTTS 或 FunASR，输入为波形、采样率、字符时间戳和 `connect` 范围。

### 5.2 `connect_candidate_selector.py`

保留为纯逻辑模块，负责：

- 强制对齐时间戳规范化。
- 对齐字符到合成文本偏移的严格映射。
- 构造标签内部相邻字符边界。
- 音频质量、对齐完整性和 token 间隔评分。

### 5.3 `connect_candidate_pipeline.py`

运行时编排模块负责：

- 保存原始候选。
- 调用原始强制对齐和质量校验。
- 调用保守波形处理器。
- 保存处理候选。
- 调用二次强制对齐和质量校验。
- 比较原始与处理版本。
- 处理失败时回退原始候选。
- 输出完整选择证据。

### 5.4 `indextts/infer_v2.py`

保持当前候选生成职责，不包含能量分析或波形编辑算法。选择器返回的最终波形继续进入现有 segment 间隔、拼接和真实时间戳计算。

### 5.5 `cli_v2.py`

增加少量业务参数并构造处理选项，不实现声学算法。

## 6. 数据模型

```python
@dataclass(frozen=True)
class ConservativeProcessingOptions:
    """Configure guarded low-energy compression inside connect spans."""

    enabled: bool = True
    frame_ms: float = 5.0
    hop_ms: float = 2.5
    boundary_guard_ms: float = 20.0
    minimum_low_energy_ms: float = 30.0
    residual_gap_ms: float = 20.0
    maximum_shorten_ms: float = 120.0
    crossfade_ms: float = 8.0
    relative_drop_db: float = 18.0
    absolute_ceiling_dbfs: float = -40.0
    zero_crossing_search_ms: float = 3.0


@dataclass(frozen=True)
class BoundaryEdit:
    """Describe one attempted connect-boundary waveform edit."""

    left_text: str
    right_text: str
    original_gap_ms: float
    search_start_sample: int
    search_end_sample: int
    low_energy_start_sample: int | None
    low_energy_end_sample: int | None
    removed_samples: int
    crossfade_samples: int
    processed: bool
    skip_reason: str | None


@dataclass(frozen=True)
class ProcessedCandidate:
    """Return a waveform and every guarded edit decision."""

    waveform: object
    edits: tuple[BoundaryEdit, ...]
    total_removed_samples: int
```

所有毫秒参数在处理入口转换为整数样本，实际删除和交叉淡化只使用样本下标。

## 7. 低能量检测

### 7.1 搜索区间

对于相邻字符 `left` 和 `right`：

```text
raw_start = left.end_ms
raw_end = right.start_ms
search_start = raw_start + boundary_guard_ms
search_end = raw_end - boundary_guard_ms
```

当 `search_end <= search_start` 时不处理，原因记录为 `protected_region_overlap`。

保护区的目的是抵抗强制对齐偏移，并保护无声辅音、尾韵和起音。处理器不得扩展搜索范围到字符时间戳外部。

### 7.2 短窗 RMS

波形先转为单声道分析视图，但编辑应用于全部声道。默认使用 `5ms` 分析窗和 `2.5ms` 步长。

IndexTTS 候选当前使用 int16 量级保存；进入能量分析前必须统一归一化到 `[-1, 1]`，dBFS 以幅值 `1.0` 为 `0dBFS`。处理完成后保持原张量的数据范围和声道数，不允许重复归一化。

邻近语音参考 RMS 从左字符末尾前 `80ms` 和右字符开始后 `80ms` 的有效样本计算。低能量阈值同时满足：

```text
frame_dbfs <= local_reference_dbfs - 18dB
frame_dbfs <= -40dBFS
```

两个条件必须同时成立。全零帧使用有限的最小 dBFS 值表示，禁止产生 NaN 或无穷 JSON 数值。

所有参考窗口和搜索窗口必须裁剪到当前波形样本范围。左右参考窗口均无有效有声样本时，当前边界不处理并记录 `missing_local_reference`，不得退化为全局峰值阈值。

### 7.3 可删除区间

- 只选择搜索区间中最长的连续低能量帧序列。
- 连续时长不足 `30ms` 时不处理，原因记录为 `no_continuous_low_energy_region`。
- 低能量区至少保留 `20ms`。
- 单个边界的总缩短量不得超过 `120ms`。
- 总缩短量包含交叉淡化重叠引起的时间减少。
- 计算结果为零时记录 `maximum_shortening_is_zero`。

## 8. 接缝处理

在计划切点前后各 `3ms` 范围内寻找绝对幅值最小的零交叉邻近样本。若找不到符号变化，则使用窗口内绝对幅值最小样本。

切除中央低能量区后，对左右肩部执行默认 `8ms` 等功率交叉淡化：

```text
left_gain(theta) = cos(theta)
right_gain(theta) = sin(theta)
theta: 0 -> pi/2
```

交叉淡化长度不得超过左右可用肩部长度，也不得使总缩短量超过当前边界上限。编辑后必须检查：

- 波形非空。
- 不含 NaN 或无穷值。
- 峰值不超过允许范围。
- 标签外前缀与后缀样本只允许因时间删除发生位置移动，不允许数值变化。

多个边界按原始样本位置从后向前处理，避免前一次删除破坏尚未处理的时间戳位置。

## 9. 二次对齐与候选回退

每个原始候选先完成现有强制对齐和质量校验。处理后再次使用相同文稿执行 `fa-zh` 对齐。

处理版本必须满足：

- 对齐字符数量、文本和顺序与原始文稿一致。
- 时间戳合法、单调且不重叠。
- 所有 `connect` 字符可以唯一映射。
- 不出现新的削波、静音、RMS 或时长离群问题。
- 总时长变化与 `total_removed_samples` 一致，误差不超过一个样本。

回退规则：

1. 原始候选不合格：淘汰该候选。
2. 原始候选合格但无安全编辑区：仅保留原始候选。
3. 处理后对齐失败：记录 `post_alignment_failed`，保留原始候选。
4. 处理后质量失败：记录 `post_quality_validation_failed`，保留原始候选。
5. 处理后合格：原始和处理版本共同参加最终评分。

只有三个原始候选全部因对齐或音频质量问题不合格时，整个 segment 才失败。没有找到安全低能量区不是任务失败条件。

## 10. 最终评分

对每个合格的原始或处理版本计算：

1. `connect` 内所有边界的最长连续低能量停顿最大值。
2. 所有边界连续低能量停顿总和。
3. 二次强制对齐得到的最大感知 token 间隔。
4. 二次强制对齐得到的感知 token 间隔总和。
5. 总删除时长。
6. 候选序号和版本顺序。

稳定升序排序：

```text
max_audible_low_energy_pause
total_audible_low_energy_pause
max_aligned_gap
total_aligned_gap
total_removed_duration
candidate_index
original_before_processed_when_all_scores_equal
```

前三项相同时优先删除更少的版本。处理版本没有实际改善前两项时不得仅因执行过编辑而获得优先级。

## 11. CLI 参数

首版只公开：

```text
--connect_processing conservative|off
--connect_max_shorten_ms 120
```

默认 `conservative`。其余声学参数保留在 `ConservativeProcessingOptions` 中，由代码和部署配置统一管理，避免前端提交未经标定的阈值。

现有 `--connect_candidates` 和可选 `--connect_max_gap_ms` 保持兼容。后者仍只是显式业务 SLA，不参与默认硬拒绝。

## 12. 调试产物

```text
segment_001/
  candidate_001_original.wav
  candidate_001_original_alignment.json
  candidate_001_processed.wav
  candidate_001_processed_alignment.json
  candidate_001_edits.json
  candidate_002_original.wav
  candidate_002_original_alignment.json
  candidate_002_processed.wav
  candidate_002_processed_alignment.json
  candidate_002_edits.json
  candidate_003_original.wav
  candidate_003_original_alignment.json
  candidate_003_processed.wav
  candidate_003_processed_alignment.json
  candidate_003_edits.json
  selection.json
```

没有产生处理版本时不创建对应 `processed.wav`，但必须创建 `edits.json` 并记录跳过原因。

`selection.json` 增加：

- 处理参数快照。
- 原始和处理版本的质量指标。
- 原始和二次对齐时间戳。
- 每个边界的能量阈值、保护区和删除区间。
- 原始与处理版本的评分。
- 最终候选序号和版本类型。
- 候选回退原因。
- 标签外波形不变量检查结果。

调试 JSON 使用严格 JSON，所有非有限数值写为 `null`。

## 13. 字幕与时间轴

- 处理后波形的真实样本数决定当前强制 segment 时长。
- IndexTTS 现有 segment 间隔在选中最终波形后只计算一次。
- 正常生成字幕仍与强制 segments 一一对应。
- 局部替换每个 `regenerate_segments` 项仍生成一条替换字幕。
- `speechSpeed` 继续按片段独立生效。
- 最终变速后使用实际 WAV 时长比例更新时间轴。
- 后续字幕使用处理后 replacement 时长计算累计偏移。
- 禁止按字符、标点或 `max_char_len` 二次拆分字幕时间。

## 14. 与现有功能的隔离

| 功能 | 行为 |
|---|---|
| 无 `connect` | 不创建处理器、不加载 FunASR、不增加候选 |
| `connect_processing=off` | 保留当前候选择优，不修改波形 |
| `pause` | 保持独立动作，禁止在 `connect` 内部 |
| 发音设置 | 使用现有对齐 token 到合成字符映射 |
| 替换发音 | 合成、字幕和对齐文本继续分离 |
| 不同 `speechSpeed` | 每个 replacement 独立评分、处理和变速 |
| 字幕数量 | 不受候选数和编辑次数影响 |
| 标签外音频 | 样本值不修改，只随删除量发生时间移动 |

## 15. 测试设计

### 15.1 纯波形单元测试

- 只删除两个保护区之间的低能量样本。
- 同时满足相对和绝对阈值才允许删除。
- 有声区、短低能量区和标签外区间不修改。
- 单边界总缩短不超过 `120ms`。
- 处理后至少保留 `20ms` 低能量间隔。
- 零交叉搜索结果位于允许窗口。
- 等功率交叉淡化不产生 NaN、削波或样本跳变。
- 多边界从后向前处理后样本数和删除记录正确。
- 无安全编辑区时返回原始波形和明确原因。

### 15.2 选择器测试

- 三个候选都执行处理尝试。
- 处理版本改善可听停顿时被优先选择。
- 处理无改善时原始版本优先。
- 二次对齐失败时回退原始候选。
- 处理质量失败时回退原始候选。
- 三个原始候选全部不合格时严格失败。
- 调试目录包含全部必要原始、处理和选择记录。

### 15.3 CLI 与字幕测试

- 默认启用 `conservative`。
- `off` 完全保留当前行为。
- 无 `connect` 时处理器不创建。
- 正常生成使用处理后真实 segment 时间戳。
- 局部替换使用当前请求的 `speechSpeed`。
- 一个 replacement 仍只产生一条字幕。
- 多 replacement 的后续字幕累计偏移使用各自处理后时长。
- 处理失败不产生正式输出，但保留调试证据。

### 15.4 GPU 与听感验收

- 对比三个 original、三个 processed 和最终选中版本。
- 验收短标签“舞蹈”和长标签“课程门户首页”。
- 标签内部停顿明显缩短且无吞字、爆音、尾音重复或节奏突变。
- 标签外“副屏组件”等相邻文字不被强制连接。
- 原本已连续的候选保持原样或只发生极小编辑。
- 不同片段 `speechSpeed` 独立生效。
- SRT、JSON 和最终音频时长一致。

## 16. 发布与失败安全

- 所有原始候选、处理、二次对齐和选择完成后，才把最终波形加入正式音频。
- 选择器异常时不发布 MP3、SRT 或 JSON。
- 失败保留已完成的候选和编辑调试文件。
- 不覆盖已有调试文件或正式输出。
- 原输入音频和字幕始终只读。

## 17. 修订记录

| 日期 | 内容 |
|---|---|
| 2026-08-02 | 初版：三个候选全部执行保守低能量微压缩、二次对齐、原始回退和真实字幕时间轴。 |
