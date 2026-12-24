# 中文录音转文字 + 说话人区分（FunASR，纯 CPU）

基于 [FunASR](https://github.com/modelscope/FunASR)，一次完成：

- 语音识别：Paraformer-zh，支持热词
- 人声检测（VAD）：FSMN-VAD
- 标点恢复：CT-Punc
- 说话人区分：CAM++

## 安装

需要 Python 3.9–3.12。

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install "torch<2.16" torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

建议同时安装 [ffmpeg](https://ffmpeg.org/)（macOS: `brew install ffmpeg`，Ubuntu: `sudo apt install ffmpeg`）。装了之后 mp3、m4a、mp4 等格式都会先统一转成 16kHz 单声道 wav 再识别。

第一次运行会自动从 ModelScope 下载约 1GB 模型，保存在 `~/.cache/modelscope`。不需要账号，也不需要 token。如果在海外，ModelScope 下载慢，可以加 `--hub hf` 改从 HuggingFace 下载。

## 使用

```bash
python transcribe.py meeting.mp3                    # 自动估计人数，输出 meeting.txt
python transcribe.py meeting.mp3 -n 2               # 已知 2 人，区分更准
python transcribe.py meeting.mp3 -f all -o out/     # 同时输出 txt / srt / json
python transcribe.py a.wav b.m4a --hotword "张三 李四 达摩院"
```

输出示例（txt）：

```
[00:00:01] 说话人1：大家好，今天我们讨论一下下季度的计划。
[00:00:06] 说话人2：好的，我先说一下市场这边的情况。
```

| 参数 | 说明 |
|---|---|
| `-n/--speakers` | 已知说话人数。知道人数时一定要填，效果明显更好 |
| `--max-speakers` | 自动估计人数时的上限，默认 10 |
| `--hotword` | 热词，用空格分隔；也可以传一个每行一个词的文件。适合人名、专有名词 |
| `-f/--format` | `txt` / `srt` / `json` / `all` |
| `-o/--out-dir` | 输出目录，默认和音频放在同一目录 |
| `--threads` | CPU 线程数，默认用全部核心 |
| `--no-merge` | 不合并同一个人的连续句子 |

## 注意事项

- PyTorch 必须低于 2.16。2.16 删除了 `torch.jit.script`，会导致报错 `model 'SeacoParaformer' is not registered`。
- “说话人1/2”是匿名编号，只在单个文件内有效，不同文件之间不对应。
- 一句话只会分给一个说话人。两人抢话、声音重叠的地方容易分错。
- 录音很短（有效语音少于约 15 秒）时，`-n` 可能不生效，这时所有内容会被标成同一个人。修复已经合并到 FunASR 源码（[PR #4079](https://github.com/modelscope/FunASR/pull/4079)），但 1.4.29 版本还没有包含。急需的话可以从源码安装：`pip install git+https://github.com/modelscope/FunASR.git`。
