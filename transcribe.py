#!/usr/bin/env python3
"""中文录音转文字 + 说话人区分（FunASR，纯 CPU）。

用法:
    python transcribe.py meeting.mp3
    python transcribe.py a.wav b.m4a --speakers 2 --format all
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FORMATS = ("txt", "srt", "json")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="中文录音转文字并区分说话人（FunASR，CPU）")
    p.add_argument("audio", nargs="+", help="音频/视频文件（wav/mp3/m4a/mp4 等）")
    p.add_argument("-n", "--speakers", type=int, help="已知说话人数；不填则自动估计")
    p.add_argument("--max-speakers", type=int, default=10, help="自动估计时的人数上限（默认 10）")
    p.add_argument("--hotword", help="热词，空格分隔，如 '张三 李四 达摩院'；也可传一个每行一个词的文件路径")
    p.add_argument("-f", "--format", choices=FORMATS + ("all",), default="txt", help="输出格式（默认 txt）")
    p.add_argument("-o", "--out-dir", help="输出目录（默认与音频同目录）")
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4, help="CPU 线程数（默认全部核心）")
    p.add_argument("--no-merge", action="store_true", help="不合并同一说话人的连续句子")
    p.add_argument("--hub", choices=("ms", "hf"), default="ms", help="模型下载源：ms=ModelScope（默认，国内快），hf=HuggingFace")
    args = p.parse_args(argv)
    if args.speakers is not None and args.speakers < 1:
        p.error("--speakers 必须是正整数")
    if args.max_speakers < 1:
        p.error("--max-speakers 必须是正整数")
    return args


def to_wav16k(src: Path, tmpdir: str) -> str:
    """用 ffmpeg 转成 16kHz 单声道 wav；没有 ffmpeg 时直接交给 FunASR 解码。"""
    if not shutil.which("ffmpeg"):
        return str(src)
    dst = Path(tmpdir) / f"{src.stem}.wav"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )
    return str(dst)


def build_model(args):
    from funasr import AutoModel

    return AutoModel(
        model="paraformer-zh",   # SeACo-Paraformer，支持热词
        vad_model="fsmn-vad",
        punc_model="ct-punc",
        spk_model="cam++",
        max_num_spks=args.max_speakers,
        device="cpu",
        ngpu=0,
        ncpu=args.threads,
        hub=args.hub,
        disable_update=True,
    )


def to_segments(sentences, merge=True):
    """sentence_info -> [{speaker, start, end, text}]，时间单位为秒。"""
    segs = []
    for s in sentences:
        text = s.get("text", "").strip()
        if not text:
            continue
        spk = s.get("spk")
        seg = {
            "speaker": f"说话人{spk + 1}" if isinstance(spk, int) else "说话人?",
            "start": s["start"] / 1000,
            "end": s["end"] / 1000,
            "text": text,
        }
        if merge and segs and segs[-1]["speaker"] == seg["speaker"]:
            segs[-1]["end"] = seg["end"]
            segs[-1]["text"] += seg["text"]
        else:
            segs.append(seg)
    return segs


def fmt_ts(sec, srt=False):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}" if srt else f"{h:02d}:{m:02d}:{s:02d}"


def render(segs, fmt):
    if fmt == "txt":
        return "\n".join(f"[{fmt_ts(x['start'])}] {x['speaker']}：{x['text']}" for x in segs) + "\n"
    if fmt == "srt":
        return "\n".join(
            f"{i}\n{fmt_ts(x['start'], True)} --> {fmt_ts(x['end'], True)}\n{x['speaker']}：{x['text']}\n"
            for i, x in enumerate(segs, 1)
        )
    return json.dumps(segs, ensure_ascii=False, indent=2) + "\n"


def main(argv=None):
    args = parse_args(argv)
    files = [Path(a).expanduser().resolve() for a in args.audio]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        sys.exit(f"文件不存在: {', '.join(missing)}")

    hotword = args.hotword
    if hotword and Path(hotword).is_file():
        hotword = " ".join(w.strip() for w in Path(hotword).read_text(encoding="utf-8").splitlines() if w.strip())

    print("加载模型中（首次运行会自动下载约 1GB 模型）...", file=sys.stderr)
    model = build_model(args)
    formats = FORMATS if args.format == "all" else (args.format,)

    for f in files:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            wav = to_wav16k(f, tmp)
            opts = {"batch_size_s": 300, "preset_spk_num": args.speakers}
            if hotword:
                opts["hotword"] = hotword
            res = model.generate(input=wav, **opts)

        sentences = res[0].get("sentence_info", []) if res else []
        segs = to_segments(sentences, merge=not args.no_merge)
        out_dir = Path(args.out_dir) if args.out_dir else f.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            out = out_dir / f"{f.stem}.{fmt}"
            out.write_text(render(segs, fmt), encoding="utf-8")
            print(f"已保存: {out}", file=sys.stderr)

        n_spk = len({x["speaker"] for x in segs})
        print(f"{f.name}: {len(segs)} 段, {n_spk} 位说话人, 用时 {time.time() - t0:.1f}s", file=sys.stderr)
        if args.format == "txt" and len(files) == 1:
            print(render(segs, "txt"), end="")


if __name__ == "__main__":
    main()
