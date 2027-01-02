"""提交两道独立问题。再次运行同一命令读取状态和结果，不重复提交。"""

import asyncio
import os
import sys
from pathlib import Path
from uuid import uuid4

from yawn_inference import (
    BatchItem,
    Provider,
    RemoteJob,
    SubmissionUnknown,
    submit_batch,
)


async def main(folder: Path) -> None:
    p = Provider("openai", os.environ["OPENAI_API_KEY"], owner="personal")
    path = folder / "batch.json"
    if not folder.exists():
        folder.mkdir()
        reference = uuid4().hex
        (folder / "reference.txt").write_text(reference, encoding="utf-8")
        try:
            job = await submit_batch(
                p,
                [
                    BatchItem("line", "一句话解释等高线。"),
                    BatchItem("scale", "一句话解释比例尺。"),
                ],
                max_output_tokens=512,
                reference=reference,
            )
        except SubmissionUnknown as error:
            print("请先对账", error.reference, error.input_file_id)
            if error.job is None:
                raise
            job = error.job
        path.write_text(job.dumps(), encoding="utf-8")
        print("已记录", job.id)
        return
    if not path.is_file():
        raise RuntimeError("目录中缺少任务记录。先核对提交状态，避免重复提交。")
    saved = RemoteJob.load(
        path.read_text(encoding="utf-8"), owner=p.owner, output_budget=1024
    )
    job = await saved.poll(p)
    print(job.status)
    for item in job.items:
        print(
            item.id,
            item.error or (item.result.text if item.result else "未知"),
            item.retryable,
        )


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
