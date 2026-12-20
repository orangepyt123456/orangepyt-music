# orangepyt-music

**AI 高精度钢琴扒谱 → 矢量五线谱 PDF → 多风格钢琴 / 128 种乐器 / 多乐器合奏母带音频 → 1080p60 写实钢琴动态瀑布流视频** 一站式开源工具链。

*End-to-end open-source studio pipeline: AI High-Resolution Piano Transcription → A4 Vector Sheet Music PDF → Multi-Style Piano / Multi-Instrument / Multi-Track Ensemble Audio Mastering → 1080p60 Photorealistic 3D Piano Waterfall Video.*

<p align="center">
  <img src="assets/demo_nitingdedao.png" alt="orangepyt-music 1080p60 Yamaha C5 写实钢琴动态瀑布流实拍效果图 — 《你听得到》" width="100%" />
  <br />
  <sub><em>实拍成片帧：《你听得到》（Yamaha C5 写实 3D 88 键键盘 · 黑檀木琴盖实时镜面反射 · 1080p60 音画毫秒级对齐）</em></sub>
</p>

---

## 核心特性 / Key Features

```mermaid
flowchart LR
    A["音视频 / B站链接 / MIDI"] --> B["AI 高精度钢琴扒谱\n(ByteDance F1=96.77%)"]
    B --> C["矢量高清五线谱 PDF\n(music21 + Verovio)"]
    B --> D["多音色 / 合奏编配引擎\n(FluidSynth + FFmpeg)"]
    D --> E["母带音频\nMP3 320k / FLAC / WAV"]
    D --> F["1080p60 写实 88 键视频\n(H.264 + AAC-LC 手机全兼容)"]
```

1. **AI 高精度钢琴转录 (`transcribe`)**
   - 内置字节跳动高精度钢琴转录模型（`Note F1 = 96.77%`、`Pedal F1 = 91.86%`），毫秒级保留真实触键力度与延音踏板；
   - 支持本地音频/视频文件、Bilibili 公开视频链接/BV号（12 线程并发高速拉取）及 `yt-dlp` 扩展；
   - 自动泛音鬼音清理、自动调性识别（Krumhansl-Schmuckler）与速度 BPM 估算。

2. **出版级矢量钢琴五线谱 (`score`)**
   - 基于 `music21` + `Verovio` + `ReportLab` 生成清晰 A4 大谱表矢量 PDF；
   - 自动居中与墨迹包围盒缩放、严格规避 Leipzig 黑框乱码、支持中文标题与乐理元数据排版。

3. **多风格钢琴音色切换 (`--instrument`)**
   | 预设 ID | 中文名称 | 音色与氛围特点 |
   | :--- | :--- | :--- |
   | `yamaha_c5` | **Yamaha C5 音乐会三角钢琴** | Salamander V3 1.26GB 16层采样，清澈通透、泛音丰富 |
   | `steinway_d` | **施坦威 Model D 音乐会大三角** | 比 Yamaha C5 更浑厚温暖、古典音乐厅包裹感极强（支持直挂本地 Steinway SF2） |
   | `felt_piano` | **毛毡立式钢琴（深夜抒情）** | 极其柔和贴耳、轻柔琴槌触感，适合深夜抒情与电影配乐 |
   | `rhodes_ep` | **复古电钢琴 Rhodes Mk I** | 温暖钟鸣与轻柔颤音合唱，专为 R&B / Neo-Soul 改编打造 |
   | `wurlitzer_ep` | **复古电钢琴 Wurlitzer 200A** | 中频扎实颗粒感强，适合复古 Soul / City-Pop |
   | `lofi_upright` | **复古立式 / Lo-Fi 磁带钢琴** | 居家怀旧立式琴频段 + 柔和磁带微颤（Wow & Flutter） |

4. **多乐器独奏与 128 种 GM 音色 (`--instrument` / `--sf2`)**
   - 内置精品预设：`music_box`（八音盒）、`nylon_guitar`（尼龙吉他）、`steel_guitar`（民谣木吉他）、`cello`（大提琴）、`violin`（小提琴）、`strings`（交响弦乐团）、`harp`（音乐会竖琴）、`flute`（长笛）、`alto_sax`（中音萨克斯）、`church_organ`（教堂管风琴）、`guzheng`（古筝/东亚拨弦）、`kalimba`（卡林巴拇指琴）；
   - 通过 `gm:0` ～ `gm:127` 即刻调用 `GeneralUser-GS.sf2` 全部 **128 种通用 MIDI 乐器**；
   - 通过 `--sf2 /path/to/custom.sf2` 或直接放入 `./soundfonts/` 目录，无缝加载任意开源/商用高采样 `.sf2` 独奏音色库。

5. **算法多乐器合奏编配 (`--ensemble`)**
   自动分析独奏 MIDI 的和声进行与低音线条，分轨渲染至各自最优 SoundFont 并由 FFmpeg 独立 EQ / 声像定位 / 母带混音：
   | 合奏预设 ID | 编配构成 | 适用场景 |
   | :--- | :--- | :--- |
   | `piano_strings` | Yamaha C5 三角钢琴 + 交响弦乐铺底 + 大提琴低音 | 流行抒情 / 影视大片感 |
   | `piano_cello` | 施坦威三角钢琴 + 独奏大提琴 | 古典室内乐 / 温柔慢歌二重奏 |
   | `rnb_trio` | Rhodes 电钢琴 + 指弹电贝斯 + 摇摆 R&B 轻鼓点 | R&B / Neo-Soul 伴奏律动 |
   | `lofi_chill` | 毛毡钢琴 + 次低音暖贝斯 + 轻刷 Lo-Fi 鼓点 | 深夜治愈 / 助眠学习 BGM |
   | `cinematic_orchestra` | 音乐会大三角 + 弦乐团 + 大提琴 + 竖琴琶音 | 电影配乐宏大收束 |
   | `music_box_lullaby` | 右手八音盒主旋律 + 左手竖琴和声床 | 童话治愈 / 摇篮曲 |

6. **1080p60 写实 3D 钢琴动态瀑布流视频 (`video`)**
   - 3D 88 键立体键盘（黑键倒角投影、白键按压下陷、左右手蓝青渐变光效）、酒红呢绒条、黑檀木亮面琴盖实时镜面反射、可定制琴盖金色标牌（自动匹配 `Yamaha C5` / `Steinway & Sons` / `Felt Piano` / `Rhodes Mk I` 等）、延音踏板能量线与触键星火；
   - 精准琴槌起音延迟校准（默认 `+14 ms`），音画毫秒级对齐；
   - 封装采用 `H.264 High@L4.2 (yuv420p, BT.709)` + `AAC-LC (48 kHz, 256 kbps)` + `+faststart`，**苹果 iOS / 安卓手机 / 微信转发下载均完美正常发声**。

---

## 快速安装 / Installation

### 1. 安装 Python 依赖与命令行工具
```bash
git clone https://github.com/orangepyt123456/orangepyt-music.git
cd orangepyt-music
pip install -e ".[transcribe]"
```

### 2. 一键下载开源模型与音色库（推荐）
项目仓库不包含百兆级二进制模型与音色包，运行一条命令即可自动下载并解压到 `./models`、`./soundfonts` 与 `./bin`：
```bash
orangepyt-music setup
```
将会自动获取：
- **ByteDance High-Res Piano Transcription**（`~172 MB`，Note F1 96.77% / Pedal F1 91.86%）
- **Salamander Grand Piano V3**（Yamaha C5 16层采样，解压后 `~1.26 GB`）
- **GeneralUser-GS v1.471**（128 种 GM 乐器 + 鼓组，`~31 MB`）
- **FluidSynth v2.6.4**（Windows 自动下载免安装版；macOS 可用 `brew install fluidsynth`，Linux 可用 `sudo apt install fluidsynth`）

> 另需系统安装 **FFmpeg**（Windows: `winget install Gyan.FFmpeg`，macOS: `brew install ffmpeg`，Linux: `sudo apt install ffmpeg`）。
> 如果你本机已有现成音色库或模型，可通过 `configs/default.yaml` 或环境变量 `ORANGEPYT_SOUNDFONTS_DIR`、`ORANGEPYT_CKPT`、`ORANGEPYT_FLUIDSYNTH`、`ORANGEPYT_FFMPEG` 直接指定，无需重复下载。

---

## 命令行使用指南 / CLI Recipes

### 查看全部支持的钢琴风格、乐器与合奏预设
```bash
orangepyt-music list-instruments
orangepyt-music list-ensembles
```

### 一条命令全流程出片（扒谱 → 五线谱 PDF → 母带 MP3 → 1080p60 动态视频）
```bash
# 1. 从 B站钢琴视频复刻 -> Yamaha C5 纯钢琴五线谱 + MP3 + 1080p60 视频
orangepyt-music pipeline "https://www.bilibili.com/video/BV1XE41167f2/" -o ./outputs/haru_haru --title "一天一天"

# 2. 用深夜「毛毡钢琴」渲染本地音频或 MIDI
orangepyt-music pipeline ./my_piano.mp3 -o ./outputs/midnight --instrument felt_piano --title "深夜独奏"

# 3. 用「钢琴 + 弦乐铺底 + 大提琴」合奏版一步出音频与视频
orangepyt-music pipeline ./my_song.mid -o ./outputs/orchestral --ensemble piano_strings --title "浅夏回响"

# 4. R&B 三重奏（Rhodes 电钢琴 + 电贝斯 + 轻鼓点）
orangepyt-music pipeline ./hongdou.mid -o ./outputs/hongdou_rnb --ensemble rnb_trio --title "红豆 (R&B Trio)"
```

### 分步精细控制
```bash
# 步骤 A：高精度 AI 扒谱（支持 --start / --end 截取片段）
orangepyt-music transcribe ./video.mp4 -o ./outputs/demo --start 10 --end 95

# 步骤 B：生成高清 A4 矢量钢琴五线谱
orangepyt-music score ./outputs/demo/transcription_events.json -o ./outputs/demo/score.pdf --title "我的钢琴曲"

# 步骤 C：任意切换钢琴风格 / 独奏乐器 / 自定义 SF2 / 多乐器合奏
orangepyt-music render ./outputs/demo/faithful_piano.mid -o ./outputs/demo/steinway.mp3 --instrument steinway_d
orangepyt-music render ./outputs/demo/faithful_piano.mid -o ./outputs/demo/lofi.mp3 --instrument lofi_upright
orangepyt-music render ./outputs/demo/faithful_piano.mid -o ./outputs/demo/guzheng.mp3 --instrument guzheng
orangepyt-music render ./outputs/demo/faithful_piano.mid -o ./outputs/demo/clarinet.mp3 --instrument gm:71
orangepyt-music render ./outputs/demo/faithful_piano.mid -o ./outputs/demo/custom.mp3 --sf2 ./soundfonts/MyCustomSteinway.sf2
orangepyt-music render ./outputs/demo/faithful_piano.mid -o ./outputs/demo/cinematic.mp3 --ensemble cinematic_orchestra

# 步骤 D：先快速预览单帧画面，确认满意后渲染 1080p60 完整成片
orangepyt-music video ./outputs/demo/faithful_piano.mid ./outputs/demo/steinway.mp3 -o ./outputs/demo/preview.png --preview --emblem "Steinway & Sons"
orangepyt-music video ./outputs/demo/faithful_piano.mid ./outputs/demo/steinway.mp3 -o ./outputs/demo/final.mp4 --title "月光" --emblem "Steinway & Sons"
```

---

## 项目结构 / Repository Layout

```text
orangepyt-music/
├── configs/
│   └── default.yaml          # 默认路径、转录、排版、母带与视频参数配置
├── examples/
│   └── quickstart.py         # Python API 调用示例
├── orangepyt_music/
│   ├── cli.py                # 统一命令行入口 (`orangepyt-music`)
│   ├── config.py             # 跨平台依赖自动发现与配置加载
│   ├── downloader.py         # 本地媒体读取 + B站 12 线程并发拉取 + yt-dlp 兜底
│   ├── transcribe.py         # ByteDance 高精度钢琴转录、泛音清理、调性/BPM 分析
│   ├── score.py              # music21 -> Verovio -> ReportLab A4 矢量五线谱引擎
│   ├── soundbanks.py         # 多风格钢琴/128种GM乐器注册表与开源音色库自动下载
│   ├── ensemble.py           # 多乐器合奏自动编配引擎（弦乐/大提琴/R&B贝斯鼓组/竖琴）
│   ├── audio.py              # FluidSynth 多音色分轨渲染 + FFmpeg 母带混音引擎
│   └── video.py              # 1080p60 写实 3D 88 键瀑布流多核视频渲染引擎
├── tests/
│   └── test_pipeline.py      # 单元测试套件
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## 运行测试 / Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## 开源致谢 / Acknowledgements

- [ByteDance High-Resolution Piano Transcription](https://github.com/bytedance/piano_transcription) (Kong et al., 2021)
- [Salamander Grand Piano V3](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html) (Alexander Holm, CC-BY-3.0)
- [GeneralUser GS SoundFont](https://schristiancollins.com/generaluser.php) (S. Christian Collins)
- [FluidSynth](https://www.fluidsynth.org/), [Verovio](https://www.verovio.org/), [music21](https://web.mit.edu/music21/), [FFmpeg](https://ffmpeg.org/)

## License

MIT License — see [LICENSE](LICENSE).
