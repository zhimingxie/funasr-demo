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
| `--chunk-min` | 分段长度（分钟），如 `15`；默认 `0` 表示整段处理 |
| `--spk-threshold` | 跨段对齐说话人的声纹相似度阈值，默认 0.5 |

## 长音频分段与断点续跑

默认整段处理，说话人区分最准。录音很长、担心中途出错时，可以加 `--chunk-min 15`，按约 15 分钟一段处理（不足 1.2 倍分段长度的音频仍整段处理），切点选在附近最安静的地方：

```bash
python transcribe.py 长录音.mp3 --chunk-min 15
```


- 每段完成后立即更新输出文件，可以边跑边看结果。
- 中途出错或按了 Ctrl+C，**重新运行同一条命令**会跳过已完成的段继续处理。进度保存在输出目录的隐藏文件夹 `.<文件名>.parts/` 里，全部完成后自动删除。
- 每段单独区分说话人，再按声纹相似度把各段的编号对齐成全局的“说话人1/2/…”。对齐偶尔会出错：同一个人被拆成两个编号时，调低 `--spk-threshold`（如 0.4）；不同的人被合并时，调高（如 0.6）。
- 分段时 `-n` 作为总人数上限使用，而不是每段的确切人数（某一段里可能只有部分人说话）。想让 `-n` 严格生效，就不要加 `--chunk-min`。

## 注意事项

- PyTorch 必须低于 2.16。2.16 删除了 `torch.jit.script`，会导致报错 `model 'SeacoParaformer' is not registered`。
- “说话人1/2”是匿名编号，只在单个文件内有效，不同文件之间不对应。
- 一句话只会分给一个说话人。两人抢话、声音重叠的地方容易分错。
- FunASR 需要 1.4.30 及以上版本。旧版本处理长录音且不指定 `-n` 时，会报错 `Cannot interpret 'torch.float32' as a data type`。
