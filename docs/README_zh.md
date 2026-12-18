
<div align="center">
<img src='../assets/index_icon.png' width="250"/>
</div>

<div align="center">
<a href="README_zh.md" style="font-size: 24px">简体中文</a> | 
<a href="../README.md" style="font-size: 24px">English</a>
</div>

##  👉🏻 IndexTTS2 👈🏻

<center><h3>IndexTTS2：情感表达与时长可控的自回归零样本语音合成突破</h3></center>

[![IndexTTS2](../assets/IndexTTS2_banner.png)](../assets/IndexTTS2_banner.png)

<div align="center">
  <a href='https://arxiv.org/abs/2506.21619'>
    <img src='https://img.shields.io/badge/ArXiv-2506.21619-red?logo=arxiv'/>
  </a>
  <br/>
  <a href='https://github.com/index-tts/index-tts'>
    <img src='https://img.shields.io/badge/GitHub-Code-orange?logo=github'/>
  </a>
  <a href='https://index-tts.github.io/index-tts2.github.io/'>
    <img src='https://img.shields.io/badge/GitHub-Demo-orange?logo=github'/>
  </a>
  <br/>
  <a href='https://huggingface.co/spaces/IndexTeam/IndexTTS-2-Demo'>
    <img src='https://img.shields.io/badge/HuggingFace-Demo-blue?logo=huggingface'/>
  </a>
  <a href='https://huggingface.co/IndexTeam/IndexTTS-2'>
    <img src='https://img.shields.io/badge/HuggingFace-Model-blue?logo=huggingface' />
  </a>
  <br/>
  <a href='https://modelscope.cn/studios/IndexTeam/IndexTTS-2-Demo'>
    <img src='https://img.shields.io/badge/ModelScope-Demo-purple?logo=modelscope'/>
  </>
  <a href='https://modelscope.cn/models/IndexTeam/IndexTTS-2'>
    <img src='https://img.shields.io/badge/ModelScope-Model-purple?logo=modelscope'/>
  </a>
</div>

### 摘要

现有自回归大规模文本转语音（TTS）模型在语音自然度方面具有优势，但其逐token生成机制难以精确控制合成语音的时长。这在需要严格视音频同步的应用（如视频配音）中成为显著限制。

本文提出了IndexTTS2，创新性地提出了一种通用且适用于自回归模型的语音时长控制方法。

该方法支持两种生成模式：一种可显式指定生成token数量以精确控制语音时长；另一种则自由自回归生成语音，同时忠实还原输入提示的韵律特征。

此外，IndexTTS2实现了情感表达与说话人身份的解耦，可独立控制音色和情感。在零样本设置下，模型能准确复刻目标音色（来自音色提示），同时完美还原指定的情感语调（来自风格提示）。

为提升高情感表达下的语音清晰度，我们引入GPT潜在表示，并设计了三阶段训练范式，提升生成语音的稳定性。为降低情感控制门槛，我们基于文本描述微调Qwen3，设计了软指令机制，有效引导语音生成所需情感。

多数据集实验结果表明，IndexTTS2在词错误率、说话人相似度和情感保真度方面均超越现有零样本TTS模型。音频样例见：<a href="https://index-tts.github.io/index-tts2.github.io/">IndexTTS2演示页面</a>。

**Tips:** 如需更多信息请联系作者。商业合作请联系 <u>indexspeech@bilibili.com</u>。

### IndexTTS2体验

<div align="center">

**IndexTTS2：语音未来，现已生成**

[![IndexTTS2 Demo](../assets/IndexTTS2-video-pic.png)](https://www.bilibili.com/video/BV136a9zqEk5)

*点击图片观看IndexTTS2介绍视频*

</div>

### 联系方式

QQ群：663272642(4群) 1013410623(5群) \
Discord：https://discord.gg/uT32E7KDmy  \
邮箱：indexspeech@bilibili.com  \
欢迎加入我们的社区！🌏  \
欢迎大家交流讨论！

> [!CAUTION]
> 感谢大家对bilibili indextts项目的支持与关注！
> 请注意，目前由核心团队直接维护的**官方渠道仅有**: [https://github.com/index-tts/index-tts](https://github.com/index-tts/index-tts).
> ***其他任何网站或服务均非官方提供***，我们对其内容及安全性、准确性和及时性不作任何担保。
> 为了保障您的权益，建议通过上述官方渠道获取bilibili indextts项目的最新进展与更新。


## 📣 更新日志

- `2025/09/08` 🔥🔥🔥  IndexTTS-2全球发布！
    - 首个支持精确合成时长控制的自回归TTS模型，支持可控与非可控模式。<i>本版本暂未开放该功能。</i>
    - 模型实现高度情感表达的语音合成，支持多模态情感控制。
- `2025/05/14` 🔥🔥 IndexTTS-1.5发布，显著提升模型稳定性及英文表现。
- `2025/03/25` 🔥 IndexTTS-1.0发布，开放模型权重与推理代码。
- `2025/02/12` 🔥 论文提交arXiv，发布演示与测试集。

## 🖥️ 神经网络架构

IndexTTS2架构总览：

<picture>
  <img src="../assets/IndexTTS2.png"  width="800"/>
</picture>

主要创新点：

 - 提出自回归TTS模型的时长自适应方案。IndexTTS2是首个将精确时长控制与自然时长生成结合的自回归零样本TTS模型，方法可扩展至任意自回归大模型。
 - 情感与说话人特征从提示中解耦，设计特征融合策略，在高情感表达下保持语义流畅与发音清晰，并开发了基于自然语言描述的情感控制工具。
 - 针对高表达性语音数据缺乏，提出高效训练策略，显著提升零样本TTS情感表达至SOTA水平。
 - 代码与预训练权重将公开，促进后续研究与应用。

## 模型下载

| **HuggingFace**                                          | **ModelScope** |
|----------------------------------------------------------|----------------------------------------------------------|
| [😁 IndexTTS-2](https://huggingface.co/IndexTeam/IndexTTS-2) | [IndexTTS-2](https://modelscope.cn/models/IndexTeam/IndexTTS-2) |
| [IndexTTS-1.5](https://huggingface.co/IndexTeam/IndexTTS-1.5) | [IndexTTS-1.5](https://modelscope.cn/models/IndexTeam/IndexTTS-1.5) |
| [IndexTTS](https://huggingface.co/IndexTeam/Index-TTS) | [IndexTTS](https://modelscope.cn/models/IndexTeam/Index-TTS) |

## 使用说明

### ⚙️ 环境配置

1. 请确保已安装 [git](https://git-scm.com/downloads) 和 [git-lfs](https://git-lfs.com/)。

在仓库中启用Git-LFS：

```bash
git lfs install
```

2. 下载代码：

```bash
git clone https://github.com/index-tts/index-tts.git && cd index-tts
git lfs pull  # 下载大文件
```

3. 安装 [uv 包管理器](https://docs.astral.sh/uv/getting-started/installation/)。
   *必须*使用uv保证依赖环境可靠。

> [!TIP]
> **快速安装方法：**
> 
> uv安装方式多样，详见官网。也可快速安装：
> 
> ```bash
> pip install -U uv
> ```

> [!WARNING]
> 本文档仅支持uv安装。其他工具如conda/pip无法保证依赖正确，可能导致*偶发bug、报错、GPU加速失效*等问题。
> 
> uv比pip快[115倍](https://github.com/astral-sh/uv/blob/main/BENCHMARKS.md)，强烈推荐。

4. 安装依赖：

使用uv安装依赖时，会创建虚拟环境，将所有依赖安装到`.venv`目录：

```bash
uv sync --all-extras
```

如中国大陆地区用户下载缓慢，可选用国内镜像：

```bash
uv sync --all-extras --default-index "https://mirrors.aliyun.com/pypi/simple"

uv sync --all-extras --default-index "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
```

> [!TIP]
> **可选功能：**
> 
> - `--all-extras`：安装全部可选功能。可去除自定义。
> - `--extra webui`：安装WebUI支持（推荐）。
> - `--extra deepspeed`：安装DeepSpeed加速。

> [!IMPORTANT]
> **Windows注意：** DeepSpeed在部分Windows环境较难安装，可去除`--all-extras`。
> 
> **Linux/Windows注意：** 如遇CUDA相关报错，请确保已安装NVIDIA [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) 12.8及以上。

5. 下载模型：

HuggingFace下载：

```bash
uv tool install "huggingface-hub[cli,hf_xet]"

hf download IndexTeam/IndexTTS-2 --local-dir=checkpoints
```

ModelScope下载：

```bash
uv tool install "modelscope"

modelscope download --model IndexTeam/IndexTTS-2 --local_dir checkpoints
```

> [!NOTE]
> 项目首次运行还会自动下载部分小模型。如网络访问HuggingFace较慢，建议提前设置：
> 
> ```bash
> export HF_ENDPOINT="https://hf-mirror.com"
> ```

#### 🖥️ PyTorch GPU 加速检测

可运行脚本检测机器是否有GPU，以及是否安装了GPU版本的PyTorch。（如PyTorch版本不对，可能使用CPU启动，推理会非常慢）

```bash
uv run tools/gpu_check.py
```

### 🔥 IndexTTS2快速体验

#### 🌐 Web演示

```bash
uv run webui.py
```

浏览器访问 `http://127.0.0.1:7860` 查看演示。

可通过命令行参数开启FP16推理（降低显存占用）、DeepSpeed加速、CUDA内核编译加速等。可运行以下命令查看所有选项：

```bash
uv run webui.py -h
```

祝使用愉快！

#### 📝 Python脚本调用

用`uv run <file.py>`保证程序在uv创建的虚拟环境下运行。部分情况需要指定`PYTHONPATH`。

示例：

```bash
PYTHONPATH="$PYTHONPATH:." uv run indextts/infer_v2.py
```

以下为IndexTTS2脚本调用示例：

1. 单一参考音频（音色克隆）：

```python
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_fp16=False, use_cuda_kernel=False, use_deepspeed=False)
text = "Translate for me, what is a surprise!"
tts.infer(spk_audio_prompt='examples/voice_01.wav', text=text, output_path="gen.wav", verbose=True)
```

2. 指定情感参考音频：

```python
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_fp16=False, use_cuda_kernel=False, use_deepspeed=False)
text = "酒楼丧尽天良，开始借机竞拍房间，哎，一群蠢货。"
tts.infer(spk_audio_prompt='examples/voice_07.wav', text=text, output_path="gen.wav", emo_audio_prompt="examples/emo_sad.wav", verbose=True)
```

3. 可调节情感参考音频的权重（`emo_alpha`，范围0.0-1.0，默认1.0）：

```python
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_fp16=False, use_cuda_kernel=False, use_deepspeed=False)
text = "酒楼丧尽天良，开始借机竞拍房间，哎，一群蠢货。"
tts.infer(spk_audio_prompt='examples/voice_07.wav', text=text, output_path="gen.wav", emo_audio_prompt="examples/emo_sad.wav", emo_alpha=0.9, verbose=True)
```

4. 可直接指定8维情感向量 `[高兴, 愤怒, 悲伤, 害怕, 厌恶, 忧郁, 惊讶, 平静]`，可用`use_random`开启随机情感采样（默认False）：

> [!NOTE]
> 开启随机采样会降低音色的还原度。

```python
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_fp16=False, use_cuda_kernel=False, use_deepspeed=False)
text = "对不起嘛！我的记性真的不太好，但是和你在一起的事情，我都会努力记住的~"
tts.infer(spk_audio_prompt='examples/voice_09.wav', text=text, output_path="gen.wav", emo_vector=[0, 0, 0.8, 0, 0, 0, 0, 0], use_random=False, verbose=True)
```

5. 可用`use_emo_text`根据文本自动生成情感向量，可用`use_random`开启随机情感采样：

```python
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_fp16=False, use_cuda_kernel=False, use_deepspeed=False)
text = "快躲起来！是他要来了！他要来抓我们了！"
tts.infer(spk_audio_prompt='examples/voice_12.wav', text=text, output_path="gen.wav", emo_alpha=0.6, use_emo_text=True, use_random=False, verbose=True)
```

6. 可直接指定情感文本描述（`emo_text`），实现文本与情感分离控制：

```python
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_fp16=False, use_cuda_kernel=False, use_deepspeed=False)
text = "快躲起来！是他要来了！他要来抓我们了！"
emo_text = "你吓死我了！你是鬼吗？"
tts.infer(spk_audio_prompt='examples/voice_12.wav', text=text, output_path="gen.wav", emo_alpha=0.6, use_emo_text=True, emo_text=emo_text, use_random=False, verbose=True)
```

> [!TIP]
> **拼音使用注意事项:**
> 
> IndexTTS2依然支持中文字符与拼音混合建模。
> 在使用时，如果需要精确的发音控制，请输入包含特定拼音标注的文本来触发拼音控制功能。
> 需要注意的是：拼音控制并不是对所有声母韵母（辅音、元音）组合都生效，系统仅保留中文合法拼音的发音。
> 具体合法情况可参考项目中的`checkpoints/pinyin.vocab`文件。
>
> 参考样例:
> ```
> 之前你做DE5很好，所以这一次也DEI3做DE2很好才XING2，如果这次目标完成得不错的话，我们就直接打DI1去银行取钱。
> ```

### 旧版IndexTTS1使用指南

如果需要使用旧的IndexTTS1.5模型，可以import旧模块：

```python
from indextts.infer import IndexTTS
tts = IndexTTS(model_dir="checkpoints",cfg_path="checkpoints/config.yaml")
voice = "examples/voice_07.wav"
text = "大家好，我现在正在bilibili 体验 ai 科技，说实话，来之前我绝对想不到！AI技术已经发展到这样匪夷所思的地步了！比如说，现在正在说话的其实是B站为我现场复刻的数字分身，简直就是平行宇宙的另一个我了。如果大家也想体验更多深入的AIGC功能，可以访问 bilibili studio，相信我，你们也会吃惊的。"
tts.infer(voice, text, 'gen.wav')
```

详细信息见 [README_INDEXTTS_1_5](archive/README_INDEXTTS_1_5.md)，或访问 <a href="https://github.com/index-tts/index-tts/tree/v1.5.0">index-tts:v1.5.0</a>。

## CLI 运行时配置

`cli_v2.py` 会在导入模型前加载严格的本地运行时配置。使用 `--runtime_config <路径>` 可指定 YAML；未传时默认读取仓库内的 `configs/runtime.yaml`。

完整 YAML 结构如下，根节点和每个分区都拒绝未知或缺失字段：

```yaml
huggingface:
  cache_dir: ../checkpoints/hf_cache
  offline: true

whisperx:
  runtime_dir: ../../whisperx
  model_dir: ../checkpoints/whisperx/zh
  language: zh
  device: cuda

funasr:
  model: ../checkpoints/funasr/fa-zh
  model_revision: v2.0.4
  device: cpu
```

`huggingface.cache_dir`、`whisperx.runtime_dir`、`whisperx.model_dir` 和显式相对的 `funasr.model` 都相对于 YAML 文件所在目录解析，与启动命令的当前目录无关。`huggingface.offline` 必须为 `true`；启动时强制把 Hugging Face、Transformers 和 Datasets 离线变量设为 `1`。已有的非空 `HF_HUB_CACHE` 优先于 YAML，环境变量缺失或为空时才使用 `huggingface.cache_dir`，其他环境变量保持不变。

WhisperX 不会在推理时执行普通 `uv run`。它固定调用 `whisperx.runtime_dir` 内的解释器（POSIX 为 `.venv/bin/python`，Windows 为 `.venv/Scripts/python.exe`）运行同目录的 `align.py`，并只使用 `whisperx.model_dir` 指向的本地模型。运行目录、解释器、脚本或模型目录缺失时，程序会在启动子进程前给出中文提示；请在联网环境中手动完成 WhisperX 环境安装和模型下载，再离线重试。

FunASR 只接受显式本地目录，不接受 `fa-zh` 或命名空间模型 ID。快照必须同时包含 `model.pt`，以及 `configuration.json` 或 `config.yaml` 中至少一个配置文件。目录不存在或快照不完整时会在导入 FunASR、构造 `AutoModel` 前失败，并显示解析后的路径和人工下载提示；无 `connect` 的任务仍不会验证或导入 FunASR。

以下对齐参数遵循 **CLI 显式参数 > 环境变量 > YAML** 的优先级：

| CLI 参数 | 环境变量 | YAML 字段 |
|---|---|---|
| `--whisperx_model` | `WHISPERX_MODEL` | `whisperx.model_dir` |
| `--whisperx_runtime_dir` | `WHISPERX_RUNTIME_DIR` | `whisperx.runtime_dir` |
| `--whisperx_language` | `WHISPERX_LANGUAGE` | `whisperx.language` |
| `--whisperx_device` | `WHISPERX_DEVICE` | `whisperx.device` |
| `--connect_aligner_model` | `CONNECT_ALIGNER_MODEL` | `funasr.model` |
| `--connect_aligner_revision` | `CONNECT_ALIGNER_REVISION` | `funasr.model_revision` |
| `--connect_aligner_device` | `CONNECT_ALIGNER_DEVICE` | `funasr.device` |

FunASR 的 `model_revision` 会原样传入时间戳模型初始化，用于固定模型版本；设备保持为 CPU，运行时使用 `disable_update=True`。必须事先下载完整 revision，并把 `funasr.model` 配成该本地目录，不存在模型 ID 回退。

## CLI 局部重新生成音频片段

当现有 MP3 中只有少量语句需要返工时，可以输入原 MP3、原字幕和多个“开始时间、结束时间、新讲稿、片段语速”，仅重新生成指定片段。新片段采用模型实际生成时长，不强制匹配原区间；后续音频与字幕会根据累计时长差自动前移或后移。

### 修订记录

| 日期 | 修订内容 |
|---|---|
| 2026-12-18 11:17:27 +08:00 | 说明中文、混读与纯英文任务的自动字幕偏移规则，保留手动毫秒偏移和首尾静音。 |
| 2026-08-10 | 修复相邻替换片段共享 overlap 的累计偏移，并将正式输出改为目标目录 staging 后逐文件原子替换，同时保留源 artifact 权限位。 |
| 2026-08-10 | 增加严格本地运行时 YAML，记录 CLI、环境变量与 YAML 的覆盖顺序，并将 FunASR revision 纳入配置。 |
| 2026-08-08 | 拆分边界静音控制，移除 `--boundary_silence` 并不做向下兼容；改用 `--leading_silence`（开篇静音，默认 300 毫秒）与 `--trailing_silence`（结尾静音，默认 300 毫秒）分别控制音频首尾静音时长。同时支持 `--subtitle_offset` 毫秒级字幕时间偏移校准。 |
| 2026-08-02 | `connect` 默认增加保守波形处理：三个候选分别只在标签内部已对齐的连续低能量区缩短停顿，处理版重新对齐并复检；不安全时回退原版，最终字幕按选中波形的实际采样数计时。 |
| 2026-08-02 | 修正 `connect` 合格策略：`fa-zh` token 间隔默认只用于候选相对排序，不再用未经标定的 `80ms` 绝对值误杀全部候选；显式传入 `--connect_max_gap_ms` 时才启用硬 SLA。 |
| 2026-08-02 | `connect` 改为真实声学候选择优：仅含标记的 segment 生成三候选，使用 FunASR `fa-zh` 字级对齐按最终语速评分；全部不合格时失败并保留调试证据。 |
| 2026-08-02 | 预拆字幕改为一次 IndexTTS 推理中的强制 segments：整篇共享情绪上下文和模型拼接逻辑，字幕与真实 segment 时间戳一一对应。 |
| 2026-08-02 | 正常合成改为字幕语义单元生成前拆分，以真实生成时间构建字幕；禁止任何生成后字符比例拆分。 |
| 2026-08-02 | 强化精确字幕约束：任何模式都禁止按 `max_char_len` 或字符比例二次拆分时间；局部替换字幕覆盖该片段完整实际时长。 |
| 2026-08-02 | 修复默认调试输出在拼接清单写入阶段的变量错误，确保局部重合成任务可正常发布最终音频。 |
| 2026-08-02 | 修正语速策略：IndexTTS 也按片段分别使用 `speechSpeed`，允许同一任务混用语速；默认开启片段 WAV 调试输出。 |
| 2026-07-27 | 首次增加多区间局部重合成、音频拼接和字幕时间轴重建。 |

### 调用示例

```bash
uv run python cli_v2.py \
  --source_audio /data/index-tts/original.mp3 \
  --source_subtitle /data/index-tts/original.srt \
  --regenerate_segments '[["00:00:04.509","00:00:06.655","第一，具有相同的度；",1.0],["00:00:19.537","00:00:21.899","结果还是 n 度关系，",1.0]]' \
  --voice examples/sample_prompt.wav \
  --output /data/index-tts/repaired.mp3 \
  --srt /data/index-tts/repaired.srt \
  --json_subtitle /data/index-tts/repaired.json \
  --fp16
```

参数说明：

- `--source_audio`：只读的原 MP3。
- `--source_subtitle`：只读的原 SRT，或 `cli_v2.py` 当前生成的 JSON subtitle。
- `--regenerate_segments`：非空 JSON 数组；每项必须是 `HH:MM:SS.mmm` 开始时间、结束时间、非空新讲稿和大于零的有限数值 `speechSpeed`。
- `--output`：新 MP3，局部重新生成模式下必须使用 `.mp3` 扩展名。
- `--srt`、`--json_subtitle`：至少指定一个，可同时输出。
- `--debug_segments_dir`：调试目录，默认自动使用与输出音频同目录的 `<输出文件名>_debug_segments/`；保存每个 TTS 替换片段和最终拼接前所有 source/replacement piece 的 WAV 与 JSON 元数据。显式传参可覆盖默认目录。
- `--leading_silence`：在生成音频的开头填充指定毫秒数的绝对无声静音（默认 `300` 毫秒），首句字幕起点会相应向后顺延。
- `--trailing_silence`：在生成音频的结尾填充指定毫秒数的绝对无声静音（默认 `300` 毫秒），不改变字幕起止时间。
- `--subtitle_offset` 默认为 `auto`。整段合成时，中文任务（含中英混读）直接使用对齐后的时间，纯英文任务继续按首段的 `active_start` 提前字幕。显式传入毫秒数对两种语言均生效，正值提前、负值延后、`0` 表示不偏移。偏移保留第一条字幕起点，作用于第一条终点及后续字幕起止时间。音频首尾静音仍由 `--leading_silence` 和 `--trailing_silence` 控制。
- `--speed`：仅用于原有整段合成模式；局部重合成从每个片段读取 `speechSpeed`。
- `--voice`、`--emo`、`--alpha`、`--emo_text`、`--max_tokens` 和 `--markup_version`：沿用现有含义，仅作用于新片段。
- `--max_char_len`：只控制生成前字幕语义单元的最大显示长度；所有单元在一次 IndexTTS 任务中作为强制 segments 生成，字幕使用模型返回的真实 segment 时间戳，不参与生成后时间拆分。
- `--connect_candidates`：每个含 `connect` 的强制 segment 生成的候选数量，范围 `1` 至 `5`，默认 `3`；无 `connect` 时仍只生成一次。
- `--connect_max_gap_ms`：可选的标签内部最大感知字间停顿硬 SLA。默认不设置，仅按整段 `--speed` 或当前替换片段的 `speechSpeed` 折算结果对候选排序；只有业务已用真实样本标定阈值时才建议传入。
- `--connect_aligner_model`：FunASR 时间戳模型的显式本地目录，默认读取环境变量或 YAML；模型 ID 会被拒绝。
- `--connect_aligner_revision`：FunASR 模型 revision，默认读取环境变量或 YAML，用于固定本地缓存版本。
- `--connect_aligner_device`：默认读取环境变量或 YAML；首版只支持 `cpu`，避免与 IndexTTS 争用 GPU。
- `--connect_debug_dir`：含 `connect` 标记时默认使用 `<输出文件名>_connect_debug/`，保存每个候选 WAV、对齐 JSON 和最终 `selection.json`；局部替换时按 `replacement_XXX/action_XXX/segment_XXX/` 隔离。输入不含 `connect` 标记时不会创建、清空或写入该目录，即使显式传入路径也保持原样。
- `--connect_processing`：默认 `conservative`，对三个候选分别执行受保护的低能量停顿缩短；设为 `off` 时保留 Best-of-3 候选择优，但完全不编辑波形。
- `--connect_max_shorten_ms`：单个 `connect` 字符边界最多缩短的总毫秒数，默认 `120`。这是上限，不承诺一定删除；未找到足够长的安全低能量区时保持原波形。

输入限制：

- 替换区间必须按开始时间升序排列、互不重叠且位于原音频范围内。
- IndexTTS 局部重合成按片段分别使用 `speechSpeed`，允许同一任务中的片段使用不同语速。
- 每个区间必须完整覆盖一条或多条原字幕，区间边界与字幕边界允许最多 `10ms` 误差。
- 不支持只截取一条字幕中的半句话；遇到这种输入会在推理前报错。
- 输入和输出路径不能相同，输出文件已存在时拒绝覆盖。
- 每个正式 artifact 都会先完整写入其目标目录内的唯一 staging 文件，完成 flush、复制源 artifact 权限位并 close 后，再通过 `os.replace()` 原子显现。若同一进程发布后续 artifact 失败，会删除本次已发布的正式文件并清理 staging；不同目标目录之间不构成可抵御进程崩溃或断电的多文件原子事务。
- 原 MP3 会先完整解码，再与新片段一起重新编码为 MP3；未修改区域也会经历一次有损重编码。
- 每个接缝两侧使用约 `10ms` 淡入淡出降低硬切爆音，但音色、情绪、底噪或语调差异仍可能使接缝可感知。

### 服务器自动测试

本功能需要在安装了项目完整依赖的服务器环境验证。以下前两组测试不初始化 IndexTTS2 模型；完整烟测需要 GPU：

```bash
uv sync --frozen
uv lock --check
uv run python -m unittest tests.test_connect_markup tests.test_connect_candidate_selector tests.test_connect_waveform_processor -v
uv run python -m unittest tests.test_cli_v2_subtitles -v
uv run python -m unittest tests.test_audio_segment_regenerator.ParserTests tests.test_audio_segment_regenerator.TimelineTests tests.test_audio_segment_regenerator.CliModeTests tests.test_audio_segment_regenerator.PathValidationTests -v
uv run python -m unittest tests.test_audio_segment_regenerator.AudioRegenerationTests -v
uv run python -m py_compile cli_v2.py indextts/infer_v2.py audio_segment_regenerator.py connect_markup.py connect_candidate_selector.py connect_candidate_pipeline.py connect_waveform_processor.py tests/test_cli_v2_subtitles.py tests/test_audio_segment_regenerator.py
```

预期结果：测试全部显示 `OK`，`py_compile` 无输出且退出码为 `0`。

联网准备阶段下载完整 `fa-zh` 快照后，确认目标目录至少存在以下文件：

```bash
test -f checkpoints/funasr/fa-zh/model.pt
test -f checkpoints/funasr/fa-zh/configuration.json || test -f checkpoints/funasr/fa-zh/config.yaml
```

离线部署时将该目录写入 YAML 或通过 `--connect_aligner_model` 显式传入。运行期只会使用这个已验证的本地目录，不会回退到模型 ID。

模型信息：[iic/speech_timestamp_prediction-v1-16k-offline](https://modelscope.cn/models/iic/speech_timestamp_prediction-v1-16k-offline)（Apache License 2.0）。适配器会把对齐文稿转换成空格分隔的 CJK token，并严格要求返回的毫秒时间戳数量、顺序与 token 一致。

服务器可使用模型自带样例和项目固定解释器做离线烟测：

```bash
.venv/bin/python -c 'from funasr import AutoModel; p="checkpoints/funasr/fa-zh"; m=AutoModel(model=p, model_path=p, model_revision="v2.0.4", device="cpu", disable_update=True); print(m.generate(input=(f"{p}/example/asr_example.wav", f"{p}/example/text.txt"), data_type=("sound", "text")))'
```

### 服务器 GPU 手工烟测

完整的 `connect` 依赖、强制对齐、GPU A/B、字幕时间轴和失败不发布验收见 [connect_continuous_speech_server_test_zh.md](connect_continuous_speech_server_test_zh.md)。

本次保守波形处理的最终实施流程、参数、回退规则、调试结构和跨项目代码映射见 [connect_conservative_waveform_processing_implementation_zh.md](connect_conservative_waveform_processing_implementation_zh.md)。

先确认输出目标不存在，并记录输入文件哈希：

```bash
sha256sum /data/index-tts/original.mp3 /data/index-tts/original.srt
```

然后执行上面的“调用示例”。执行完成后再次运行相同的 `sha256sum`，确认两项输入哈希未变化。

检查输出音频元数据：

```bash
uv run python -c 'import torchaudio; i=torchaudio.info("/data/index-tts/repaired.mp3"); print({"sample_rate": i.sample_rate, "num_frames": i.num_frames, "seconds": i.num_frames / i.sample_rate})'
```

手工验收清单：

1. 新 MP3 可以从头到尾播放，指定的两句话已替换。
2. 未指定区间的内容完整保留，没有重复、缺失或顺序错乱。
3. 每个替换片段的前后接缝没有明显爆音，并记录底噪、情绪或语调是否有可感知差异。
4. 第一处替换之后的字幕已按第一处时长差移动。
5. 第二处替换之后的字幕已按两处累计时长差移动。
6. SRT 与 JSON 的字幕文本及起止时间一致。
7. JSON 的 `audio_file`、`sample_rate`、`total_seconds` 与新 MP3 一致。
8. 最后一条字幕结束时间不超过新 MP3 总时长。
9. 含 `connect` 的 segment 只生成三候选；其他 segment 仍生成一个候选。
10. `selection.json` 中 `selectedVersion` 为 `original` 或 `processed`；如果选中 `processed`，其 `totalRemovedSamples` 必须大于零，且处理后强制对齐及质量复检均通过。
11. `[connect:课程门户首页]副屏组件` 只改变“课程门户首页”内部连续性，不强制连接后面的“副屏组件”。

失败用例检查：

- 传入重叠区间，应在首次 TTS 推理前报错，并显示冲突的替换项序号。
- 传入不同的片段 `speechSpeed`，应分别生成对应片段，并在拼接后正确重建字幕时间轴。

调试尾音或拼接问题时，可增加：

```bash
--debug_segments_dir /data/index-tts/debug_segments
```

目录中 `replacement_XXX.wav` 是原始 TTS 片段；`piece_XXX_source.wav` 和 `piece_XXX_replacement.wav` 是实际传入最终拼接的全部片段；`splice_manifest.json` 记录拼接顺序、原始区间、片段类型和实际时长。如果 replacement WAV 已经出现末字重复，问题来自 TTS 生成；如果 replacement 正常但某个 piece 或最终 MP3 异常，再检查淡化、切点或 MP3 编码。
- 传入只覆盖半条字幕的区间，应显示匹配到的原字幕起止时间。
- 将输出路径设置成输入路径，应拒绝执行且输入哈希不变。
- 预先创建任一输出文件，应拒绝覆盖且不产生其他正式输出。

## 演示

### IndexTTS2: [[论文]](https://arxiv.org/abs/2506.21619); [[演示]](https://index-tts.github.io/index-tts2.github.io/); [[ModelScope]](https://modelscope.cn/studios/IndexTeam/IndexTTS-2-Demo); [[HuggingFace]](https://huggingface.co/spaces/IndexTeam/IndexTTS-2-Demo)

### IndexTTS1: [[论文]](https://arxiv.org/abs/2502.05512); [[演示]](https://index-tts.github.io/); [[ModelScope]](https://modelscope.cn/studios/IndexTeam/IndexTTS-Demo); [[HuggingFace]](https://huggingface.co/spaces/IndexTeam/IndexTTS)

## 致谢

1. [tortoise-tts](https://github.com/neonbjb/tortoise-tts)
2. [XTTSv2](https://github.com/coqui-ai/TTS)
3. [BigVGAN](https://github.com/NVIDIA/BigVGAN)
4. [wenet](https://github.com/wenet-e2e/wenet/tree/main)
5. [icefall](https://github.com/k2-fsa/icefall)
6. [maskgct](https://github.com/open-mmlab/Amphion/tree/main/models/tts/maskgct)
7. [seed-vc](https://github.com/Plachtaa/seed-vc)

## Bilibili 贡献者名录
我们诚挚感谢来自Bilibili的同事们，是大家的共同努力让IndexTTS系列得以实现。

### 核心作者
 - **Siyi Zhou** – 核心作者；在IndexTTS2中主导模型架构设计与训练流程优化，重点推动多语言、多情感合成等关键功能。
 - **Wei Deng** – 核心作者；在IndexTTS1中主导模型架构设计与训练流程，负责基础能力建设与性能优化。
 - **Jingchen Shu** – 核心作者；负责整体架构设计、跨语种建模方案与训练策略优化，推动模型迭代。
 - **Xun Zhou** – 核心作者；负责跨语言数据处理与实验，探索多语种训练策略，并在音质提升与稳定性评估方面作出贡献。
 - **Jinchao Wang** – 核心作者；负责模型开发与部署，构建推理框架并支持系统落地。
 - **Yiquan Zhou** – 核心作者；参与模型实验与验证，并提出并实现了基于文本的情感控制。
 - **Yi He** – 核心作者；参与模型实验与验证。
 - **Lu Wang** – 核心作者；负责数据处理与模型评测，支持模型训练与性能验证。

### 技术贡献者
 - **Yining Wang** – 技术贡献者；负责开源代码的实现与维护，支持功能适配与社区发布。
 - **Yong Wu** – 技术贡献者；参与数据处理与实验支持，保障模型训练的数据质量与迭代效率。
 - **Yaqin Huang** – 技术贡献者；参与系统性模型评估与效果跟进，提供反馈以支持迭代优化。
 - **Yunhan Xu** – 技术贡献者；在录音与数据采集方面提供指导，并从产品与运营角度提出改进建议，提升模型的易用性与实际应用效果。
 - **Yuelang Sun** – 技术贡献者；在音频录制与数据采集方面提供专业支持，保障模型训练与评测所需的高质量数据。
 - **Yihuang Liang** – 技术贡献者；参与系统性模型评估与项目推广，帮助IndexTTS项目扩大影响力并提升用户参与度。

### 技术指导
 - **Huyang Sun** – 对IndexTTS项目给予了大力支持，确保了项目的战略方向与资源保障。
 - **Bin Xia** – 参与技术方案的评审、优化与跟进，重点关注模型效果的保障。

## 📚 论文引用

🌟 如果本项目对您有帮助，请为我们点star并引用论文。

IndexTTS2:

```
@article{zhou2025indextts2,
  title={IndexTTS2: A Breakthrough in Emotionally Expressive and Duration-Controlled Auto-Regressive Zero-Shot Text-to-Speech},
  author={Siyi Zhou, Yiquan Zhou, Yi He, Xun Zhou, Jinchao Wang, Wei Deng, Jingchen Shu},
  journal={arXiv preprint arXiv:2506.21619},
  year={2025}
}
```

IndexTTS:

```
@article{deng2025indextts,
  title={IndexTTS: An Industrial-Level Controllable and Efficient Zero-Shot Text-To-Speech System},
  author={Wei Deng, Siyi Zhou, Jingchen Shu, Jinchao Wang, Lu Wang},
  journal={arXiv preprint arXiv:2502.05512},
  year={2025},
  doi={10.48550/arXiv.2502.05512},
  url={https://arxiv.org/abs/2502.05512}
}
```
