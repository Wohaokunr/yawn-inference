"""打断实时回复，再单独提交视频。录音需为 24 kHz 单声道 PCM16 WAV。"""

import argparse
import asyncio
import io
import json
import math
import os
import sqlite3
import sys
import wave
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from yawn_inference import (
    JobItem,
    Provider,
    RemoteJob,
    SubmissionUnknown,
    VideoEvidence,
    WaitTimeout,
    background,
    realtime,
    upload,
)


async def frames(path: Path) -> AsyncIterator[bytes]:
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (
            24000,
            1,
            2,
        ):
            raise ValueError("请提供 24 kHz、单声道、16 位 PCM WAV")
        while chunk := audio.readframes(1200):
            yield chunk
            await asyncio.sleep(0.05)


async def play_prefix(data: bytes) -> int:
    """Windows 同步播放最多 50 ms，等播放器返回后才报告已播进度。"""
    if sys.platform != "win32":
        raise RuntimeError("请接入本机播放器或去掉 --play")
    import winsound

    prefix = data[:2400]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", ""))
        out.writeframes(prefix)
    await asyncio.to_thread(winsound.PlaySound, buf.getvalue(), winsound.SND_MEMORY)
    return len(prefix) // 48


async def talk(
    provider: Provider,
    source: AsyncIterable[bytes],
    play: Callable[[bytes], Awaitable[int]] | None = None,
) -> None:
    """替换 source 和 play 即可接入应用。播放端停下后返回实际播出的毫秒数。"""
    print("收到的语音由 AI 生成。")
    async with realtime(provider, instructions="用中文简短回答。") as voice:
        async for pcm in source:
            await voice.append(pcm)
        await voice.commit()
        while True:
            event = await asyncio.wait_for(voice.receive(), timeout=45)
            if event.kind == "audio":
                # 第一个音频块就触发打断。无播放器时，已播放时长为零。
                heard = await play(event.audio) if play else 0
                voice.played(event.item_id, heard)
                await voice.interrupt()
            elif event.kind == "interrupted":
                print("实时会话已打断", event.usage)
                return
            elif event.kind == "done":
                raise RuntimeError(f"未收到可打断的语音，回复已结束 {event.status}")


async def submit(
    provider: Provider,
    movie: Path,
    second: float,
    folder: Path,
) -> None:
    if not math.isfinite(second) or second < 0:
        raise ValueError("请输入有效的秒数")
    folder.mkdir(exist_ok=False)
    # 跨进程任务仍然需要原文件。使用自动到期的上传，避免提前删除。
    reference = uuid4().hex
    (folder / "reference.txt").write_text(reference, encoding="utf-8")
    video = await upload(provider, movie, expires_after=3600)
    try:
        job = await background(
            provider,
            f"用 video_read 查看第 {second} 秒附近的实际画面，说明发生了什么。",
            video=video,
            reference=reference,
        )
    except SubmissionUnknown as error:
        if error.job is None:
            print("提交结果未知，请用请求标识对账，切勿重发。", error.reference)
            raise
        job = error.job
    print("请保存任务 ID 并尽快恢复", job.id)
    record = {"job": job.dumps(), "second": second}
    (folder / "video.json").write_text(json.dumps(record), encoding="utf-8")


async def resume(provider: Provider, folder: Path) -> None:
    record = json.loads((folder / "video.json").read_text(encoding="utf-8"))
    job = RemoteJob.load(record["job"], owner=provider.owner, output_budget=2048)
    try:
        job = await job.wait(provider, timeout=120)
    except WaitTimeout as e:
        print("本次等待已结束，仍可 resume", e.job.id, e.job.status)
        return

    def store(db: sqlite3.Connection, item: JobItem) -> None:
        assert item.result is not None
        second = record["second"]
        frames = [
            t
            for part in item.result.parts
            if isinstance(part, VideoEvidence)
            for t in part.timestamps
            if abs(t - second) <= 0.25
        ]
        answer = item.result.text if frames else "目标时间附近没有帧证据"
        db.execute(
            "INSERT INTO reports VALUES (?,?,?)", (item.id, json.dumps(frames), answer)
        )

    with closing(sqlite3.connect(folder / "reports.db")) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS reports(id TEXT PRIMARY KEY, frames TEXT, answer TEXT)"
        )
        added = await job.consume(provider, db, store)
        if not added:
            print("已结算，无需重复写入。")
        elif row := db.execute(
            "SELECT frames, answer FROM reports WHERE id=?", (job.id,)
        ).fetchone():
            print("实际帧时间", row[0], row[1])
        else:
            print("未生成可交付的报告", job.error or job.status)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="新建的私有任务目录，恢复时使用同一路径"
    )
    mode = parser.add_subparsers(dest="mode", required=True)
    start = mode.add_parser("start")
    start.add_argument("recording", type=Path)
    start.add_argument("movie", type=Path)
    start.add_argument("second", type=float)
    start.add_argument("--play", action="store_true", help="Windows 上播放首块的一部分")
    mode.add_parser("resume")
    args = parser.parse_args()
    # 个人脚本。多用户服务应从已认证的上下文取 owner，并配置 current 动态复核权限。
    provider = Provider("openai", os.environ["OPENAI_API_KEY"], owner="personal")
    if args.mode == "start":
        if (
            args.folder.exists()
            or not args.movie.is_file()
            or not math.isfinite(args.second)
            or args.second < 0
        ):
            parser.error("请使用新目录、有效视频路径和非负秒数")
        await talk(provider, frames(args.recording), play_prefix if args.play else None)
        await submit(provider, args.movie, args.second, args.folder)
    else:
        await resume(provider, args.folder)


if __name__ == "__main__":
    asyncio.run(main())
