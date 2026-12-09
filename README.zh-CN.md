# open-audio-restore

[English](README.en.md) · [Português](README.md) · [简体中文](README.zh-CN.md)

[下载 Windows x64 Studio 安装程序](https://github.com/theobarros22/open-audio-restore/releases/download/v0.2.0-beta.2/OpenAudioRestore-0.2.0-beta.2-windows-x64-setup.exe) · [安装与构建指南](docs/windows-installation.md#在-windows-上安装)

![open-audio-restore 音频工具概念图](docs/assets/open-audio-restore.webp)

*这是概念插图；界面、代码片段和“zero latency”不代表软件的实际行为或性能保证。*

Hollyland 多机位录音文章：[Português](docs/gravacao-multicamera-hollyland.md) · [English](docs/recording-multicamera-hollyland.en.md) · [简体中文](docs/recording-multicamera-hollyland.zh-CN.md)。

**功能说明**：[English](docs/capabilities.en.md) · [Português](docs/capabilities.pt-BR.md) · [简体中文](docs/capabilities.zh-CN.md) · [贡献指南](CONTRIBUTING.md)

open-audio-restore 是面向 Windows 的免费、开源、本地非破坏性音频工具，旨在改善语音清晰度、编辑频谱区域和处理问题录音；声音与乐器的平衡是后续目标。处理在本机进行，保留原始文件。

## 下载并了解 Studio

[查看葡萄牙语、英语和中文工具截图](docs/ferramentas-studio-trilingue.md#简体中文) · [Open Capture 界面对比](docs/open-capture.md)

[**下载 Windows x64 安装程序 — 0.2.0 beta 2**](https://github.com/theobarros22/open-audio-restore/releases/download/v0.2.0-beta.2/OpenAudioRestore-0.2.0-beta.2-windows-x64-setup.exe) · [发布说明与 SHA-256](https://github.com/theobarros22/open-audio-restore/releases/tag/v0.2.0-beta.2)

运行安装程序，然后从「开始」菜单打开 **Open Audio Restore**。安装包包含 Python。此未签名测试版已在开发机和 GitHub 托管的 Windows Server 2022 虚拟机上测试。[安装指南](docs/windows-installation.md#在-windows-上安装)。

![已安装的 Studio，显示概览、频谱图和处理面板](docs/assets/studio-current-zh-CN.png)

已安装的 Studio 使用合成音频展示频谱图、降噪和频谱遮罩。**导出 MP4** 按钮位于语言选择框旁。

[查看 MP4 导出结果](docs/assets/studio-mp4-export.png)。

*Studio 打开合成立体声 WAV。上方是概览，下方是频谱图，右侧是处理面板。*

- **概览、频谱图和波形**支持查看音频、缩放和平移。
- **选区与处理**支持噪声样本降噪和按频率范围应用频谱掩码。
- **区域、标记和试听控件**用于整理项目片段并比较原始、处理后和残差音频。
- **项目与历史**支持保存、重新打开、撤销、重做以及导出新 WAV。
- **语言**菜单可切换葡萄牙语、英语和简体中文。

[葡萄牙语截图](docs/assets/studio-current-pt-BR.png) · [英语截图](docs/assets/studio-current-en.png)

## 项目目标

真实录音可能包含持续噪声、窄带干扰、削波、声道问题或过于突出的声音。本项目使用 Python 和可选的本地 AI，力求让每一步均可试听、测量和比较，包括 `原始 − 处理后` 的残差。

优先事项：按声道降噪、时间频率编辑和残差试听；未来评估人声与伴奏两轨分离及削波处理；保护源文件并使用非破坏性 `.oar.json` 项目。可选 AI 与分轨模型尚需验证，不能视为已经可用。

## 当前功能

- **PCM16 WAV 分块读取和位精确拆分：**检测截断，支持 Unicode 路径，左右声道分离且不覆盖已有输出。
- **频谱图与波形导航：**按声道缓存、缩放和平移；min/max 总览保留单采样脉冲及独立声道，支持选区缩放、单击导航和仅影响显示的垂直缩放。
- **噪声样本与频谱处理：**版本化声道噪声样本、平滑边缘的时间频率掩码、重叠相加重建、对齐的处理后音频与残差，以及协作式取消。
- **项目与历史：**事务式保存、持久化标记和区域、旧项目迁移、非破坏性撤销/重做；选择、试听和导出使用同一帧范围。
- **AI 基础：**后台任务、SHA-256 检验、语音适配器和经典处理回退；示例模型清单中的哈希是占位值，真实权重、许可和效果尚未批准。

一小时音频的波形测试及其硬件、条件和局限参见[验证报告](docs/continuation-validation.md)。测试结果不是 Studio 所有交互的性能保证。处理器当前仍可能将整个请求范围放入内存；分块读取不等于完整 DSP 流水线的内存有界。

## 使用方法

在仓库根目录使用 **Python 3.12+**。`audio.py spectrum` 需要 FFmpeg；导出 MP4 需要在 `PATH` 中同时安装 `ffmpeg` 和 `ffprobe`。

### Windows Studio

打开 **Abrir Studio.cmd** 或运行：

```powershell
python studio.py
```

使用 Studio 顶部的 **语言** 菜单，可在葡萄牙语、英语和简体中文之间切换。参见 [Studio 设计指南和界面截图](DESIGN.md)。

可打开单声道或立体声 PCM16 WAV，浏览 min/max 总览和频谱图或波形细节；缩放、选择帧范围并管理区域；按噪声样本降噪或应用频谱掩码；取消处理并试听原始、处理结果和残差；使用撤销/重做（`Ctrl+Z` / `Ctrl+Y`），保存或打开项目并导出新 WAV。

**导出 MP4** 需要一个 MP4 和与整段视频对齐、时长一致的单声道或立体声 PCM16 或 PCM24 WAV，可在未打开项目时使用。Studio 会直接复制视频包及其时间戳，将音频编码为 48 kHz AAC，并在解码后测量真峰值。必要时降低峰值并重新测量，使其符合 −1 dBTP 上限。Studio 验证交付文件中的视频包和 AAC 包，并报告相对于 WAV 的时间偏移。如果源 MP4 有参考音轨，Studio 也会与 WAV 比对；发现错位或无法确认时会停止导出。没有参考音轨时只检查 WAV 与导出文件的对齐。此功能不会自动调整同步或检查口型。导出期间可点击 **取消** 或按 `Esc`。

### 命令行

```powershell
python audio.py split entrada.wav canais
python audio.py spectrum entrada.wav espectrogramas
python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12
python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12 --residual residuo.wav
```

### 测试与基准

```powershell
python -m unittest discover -s tests -v
python test_audio.py
python -m benchmarks.run --out test-output/bench-local
```

## 路线图

| 阶段 | 内容与状态 |
|---|---|
| P0 | 可复现基线、确定性素材和基准工具已有基础。 |
| P1 | 分块读取、位精确拆分、频谱图和波形导航已实现；性能仍需按实际设备验证。 |
| P2 | 噪声样本、频谱掩码、残差、项目、区域及撤销/重做已实现；继续进行集成和真实素材验证。 |
| P3 | 本地语音 AI 基础已建立；权重、许可、真实推理与听感评估待完成。 |
| P4 | Windows 便携版、CI、第三方声明和 beta 分发待完成。 |
| P5 | 人声与伴奏分离、削波修复和平衡混音仍需实现和验证。 |

完整工程计划见[计划文档](docs/superpowers/plans/2026-12-07-open-audio-restore.md)，当前限制和证据见[验证报告](docs/continuation-validation.md)。

## 参与贡献

欢迎对音频、DSP、本地 AI、代码、基准、试听和 Windows 打包感兴趣的贡献者。请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 和[架构与协作指南](docs/COLABORACAO-ARQUITETURA.md)，了解模块、开放任务、隐私和质量要求。

## 许可证

MIT。重新分发代码时请保留版权声明与许可证。
