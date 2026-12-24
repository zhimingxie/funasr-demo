#!/usr/bin/env python3
"""中文录音转文字 + 说话人区分（FunASR，纯 CPU）。

用法:
    python transcribe.py meeting.mp3
    python transcribe.py a.wav b.m4a --speakers 2 --format all

默认整段处理。加 --chunk-min 15 可按 15 分钟分段，每段完成后立即更新输出文件；
中途出错时重新运行同一命令，会跳过已完成的段继续处理。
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
SR = 16000
CACHE_VERSION = 1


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
    p.add_argument("--chunk-min", type=float, default=0, help="分段长度（分钟），如 15；默认 0 表示整段处理")
    p.add_argument("--spk-threshold", type=float, default=0.5,
                   help="跨段对齐说话人的声纹相似度阈值（默认 0.5；同一人被拆成多个时调低，不同人被合并时调高）")
    p.add_argument("--hub", choices=("ms", "hf"), default="ms", help="模型下载源：ms=ModelScope（默认，国内快），hf=HuggingFace")
    args = p.parse_args(argv)
    if args.speakers is not None and args.speakers < 1:
        p.error("--speakers 必须是正整数")
    if args.max_speakers < 1:
        p.error("--max-speakers 必须是正整数")
    if args.chunk_min < 0:
        p.error("--chunk-min 不能为负数")
    return args


def to_wav16k(src: Path, tmpdir: str) -> str:
    """转成 16kHz 单声道 wav，便于按位置切段。优先用 ffmpeg，否则用 librosa 解码。"""
    import soundfile as sf

    try:
        info = sf.info(str(src))
        if info.samplerate == SR and info.channels == 1:
            return str(src)
    except RuntimeError:
        pass
    dst = Path(tmpdir) / "full.wav"
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
             "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)],
            check=True,
        )
    else:
        import librosa

        audio, _ = librosa.load(str(src), sr=SR, mono=True)
        sf.write(str(dst), audio, SR, subtype="PCM_16")
    return str(dst)


def plan_chunks(snd, chunk_s, search_s=30):
    """把音频切成约 chunk_s 秒的段，切点选在目标位置前后 search_s 秒内最安静的地方。"""
    import numpy as np

    total = snd.frames
    if chunk_s <= 0 or total <= chunk_s * SR * 1.2:
        return [(0, total)]
    bounds = [0]
    while total - bounds[-1] > chunk_s * SR * 1.2:
        target = bounds[-1] + int(chunk_s * SR)
        lo = max(bounds[-1] + SR, target - search_s * SR)
        hi = min(total - SR, target + search_s * SR)
        snd.seek(lo)
        x = snd.read(hi - lo, dtype="float32")
        frame = SR // 5
        n = len(x) // frame
        if n == 0:
            cut = target
        else:
            energy = (x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * frame + frame // 2
        bounds.append(cut)
    bounds.append(total)
    return list(zip(bounds[:-1], bounds[1:]))


def build_model(args):
    from funasr import AutoModel

    return AutoModel(
        model="paraformer-zh",   # SeACo-Paraformer，支持热词
        vad_model="fsmn-vad",
        punc_model="ct-punc",
        spk_model="cam++",
        max_num_spks=args.speakers or args.max_speakers,
        device="cpu",
        ngpu=0,
        ncpu=args.threads,
        hub=args.hub,
        disable_update=True,
    )


def run_chunk(model, wav_path, offset_ms, opts):
    """识别一段音频，返回绝对时间（毫秒）的句子和每个本段说话人的声纹中心。"""
    res = model.generate(input=wav_path, return_spk_center=True, **opts)
    r = res[0] if res else {}
    sentences = [
        {
            "start": s["start"] + offset_ms,
            "end": s["end"] + offset_ms,
            "text": s.get("text", ""),
            "spk": s.get("spk") if isinstance(s.get("spk"), int) else None,
        }
        for s in r.get("sentence_info", [])
    ]
    centers = r.get("spk_embedding_center")
    centers = [list(map(float, c)) for c in centers] if centers is not None else []
    return {"sentences": sentences, "centers": centers}


def align_speakers(chunks, max_spk, threshold):
    """按声纹中心把各段的本地说话人编号映射为全局编号，返回合并后的句子列表。"""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    def unit(v):
        v = np.asarray(v, dtype=float)
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

    g_centers, g_weights, out = [], [], []
    for ch in chunks:
        centers = np.asarray(ch["centers"], dtype=float)
        sents = ch["sentences"]
        local = sorted({s["spk"] for s in sents if s["spk"] is not None and s["spk"] < len(centers)})
        dur = {l: sum(s["end"] - s["start"] for s in sents if s["spk"] == l) for l in local}

        mapping = {}
        if g_centers and local:
            sim = unit(centers[local]) @ unit(np.stack(g_centers)).T
            for i, j in zip(*linear_sum_assignment(-sim)):
                if sim[i, j] >= threshold:
                    mapping[local[i]] = int(j)
        for l in local:
            if l in mapping:
                continue
            if len(g_centers) < max_spk:
                mapping[l] = len(g_centers)
                g_centers.append(centers[l])
                g_weights.append(0.0)
            else:
                mapping[l] = int(np.argmax(unit(np.stack(g_centers)) @ unit(centers[l])))

        for l, g in mapping.items():
            total = g_weights[g] + dur[l]
            if total > 0:
                g_centers[g] = (g_centers[g] * g_weights[g] + centers[l] * dur[l]) / total
                g_weights[g] = total
        out.extend({**s, "spk": mapping.get(s["spk"])} for s in sents)

    # 按首次出现的时间重新编号
    order = {}
    for s in out:
        if s["spk"] is not None and s["spk"] not in order:
            order[s["spk"]] = len(order)
    return [{**s, "spk": order.get(s["spk"])} for s in out]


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


def write_atomic(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_cache(parts_dir: Path, meta: dict):
    """读取已完成的段；参数或音频变化时清空缓存。"""
    meta_file = parts_dir / "meta.json"
    if meta_file.is_file():
        try:
            if json.loads(meta_file.read_text(encoding="utf-8")) == meta:
                done = {}
                for f in parts_dir.glob("chunk_*.json"):
                    d = json.loads(f.read_text(encoding="utf-8"))
                    done[d["index"]] = d
                return done
        except (ValueError, KeyError):
            pass
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(meta_file, json.dumps(meta, ensure_ascii=False))
    return {}


def transcribe_file(model, f: Path, args, hotword, formats):
    import soundfile as sf

    out_dir = Path(args.out_dir) if args.out_dir else f.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stat = f.stat()
    meta = {
        "version": CACHE_VERSION, "size": stat.st_size, "mtime": int(stat.st_mtime),
        "chunk_min": args.chunk_min, "speakers": args.speakers,
        "max_speakers": args.max_speakers, "hotword": hotword,
    }
    parts_dir = out_dir / f".{f.stem}.parts"
    done = load_cache(parts_dir, meta)
    max_spk = args.speakers or args.max_speakers

    def flush():
        sentences = align_speakers([done[i] for i in sorted(done)], max_spk, args.spk_threshold)
        segs = to_segments(sentences, merge=not args.no_merge)
        for fmt in formats:
            write_atomic(out_dir / f"{f.stem}.{fmt}", render(segs, fmt))
        return segs

    with tempfile.TemporaryDirectory() as tmp:
        wav = to_wav16k(f, tmp)
        with sf.SoundFile(wav) as snd:
            chunks = plan_chunks(snd, args.chunk_min * 60)
            if len(done) > len(chunks) or any(
                (done[i]["start"], done[i]["end"]) != chunks[i] for i in done if i < len(chunks)
            ):
                done.clear()
                for p in parts_dir.glob("chunk_*.json"):
                    p.unlink()
            if done:
                print(f"  从断点继续：已完成 {len(done)}/{len(chunks)} 段", file=sys.stderr)
            for i, (a, b) in enumerate(chunks):
                if i in done:
                    continue
                t0 = time.time()
                if len(chunks) == 1:
                    path = wav
                else:
                    snd.seek(a)
                    path = str(Path(tmp) / "chunk.wav")
                    sf.write(path, snd.read(b - a, dtype="int16"), SR, subtype="PCM_16")
                opts = {"batch_size_s": 300}
                # 分段时每段人数未必等于总人数，只在整段处理时把 -n 作为确切人数
                opts["preset_spk_num"] = args.speakers if len(chunks) == 1 else None
                if hotword:
                    opts["hotword"] = hotword
                try:
                    result = run_chunk(model, path, a * 1000 // SR, opts)
                except Exception:
                    if i:
                        print(f"\n第 {i + 1}/{len(chunks)} 段出错。前 {len(done)} 段结果已保存，"
                              f"重新运行同一命令会从断点继续。", file=sys.stderr)
                    raise
                done[i] = {"index": i, "start": a, "end": b, **result}
                write_atomic(parts_dir / f"chunk_{i:04d}.json", json.dumps(done[i], ensure_ascii=False))
                flush()
                if len(chunks) > 1:
                    print(f"  第 {i + 1}/{len(chunks)} 段完成（{fmt_ts(a / SR)}-{fmt_ts(b / SR)}，"
                          f"{time.time() - t0:.0f}s），输出已更新", file=sys.stderr)

    segs = flush()
    shutil.rmtree(parts_dir, ignore_errors=True)
    for fmt in formats:
        print(f"已保存: {out_dir / f'{f.stem}.{fmt}'}", file=sys.stderr)
    return segs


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
        print(f"处理: {f.name}", file=sys.stderr)
        segs = transcribe_file(model, f, args, hotword, formats)
        n_spk = len({x["speaker"] for x in segs})
        print(f"{f.name}: {len(segs)} 段, {n_spk} 位说话人, 用时 {time.time() - t0:.1f}s", file=sys.stderr)
        if args.format == "txt" and len(files) == 1:
            print(render(segs, "txt"), end="")


if __name__ == "__main__":
    main()
