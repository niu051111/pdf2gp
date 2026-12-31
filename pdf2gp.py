#!/usr/bin/env python
"""Command-line PDF tablature -> Guitar Pro 5 (.gp5) converter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
sys.path.insert(0, str(HERE))
import writer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PDF 吉他六线谱 → Guitar Pro 5 (.gp5) 第一版")
    ap.add_argument("inputs", nargs="+", help="一个或多个 PDF 文件")
    ap.add_argument("-o", "--output-dir", default=str(HERE / "GP5输出"), help="输出文件夹")
    ap.add_argument("--no-report", action="store_true", help="不写 JSON 报告")
    ap.add_argument("--force", action="store_true", help="允许覆盖已存在的 .gp5（默认跳过，防止意外覆盖）")
    args = ap.parse_args(argv)
    outdir = Path(args.output_dir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    ok = failed = 0
    for raw in args.inputs:
        src = Path(raw).expanduser().resolve()
        if not src.is_file() or src.suffix.lower() != ".pdf":
            print(f"[跳过] 不是 PDF 文件：{raw}")
            failed += 1
            continue
        dst = outdir / (src.stem + ".gp5")
        if dst.resolve() == src:
            print(f"[跳过] 输出与源文件相同：{raw}"); failed += 1; continue
        if dst.exists() and not args.force:
            print(f"[跳过] 输出已存在（用 --force 覆盖）：{dst.name}"); failed += 1; continue
        t = time.monotonic()
        try:
            tmp = dst.with_suffix(".gp5.tmp")
            try:
                report = writer.convert_pdf(src, tmp)
                tmp.replace(dst)  # atomic: a failed conversion never leaves a half file
                report["output"] = str(dst)
            finally:
                tmp.unlink(missing_ok=True)
            report["source"] = str(src)
            report["elapsed_seconds"] = round(time.monotonic() - t, 2)
            if not args.no_report:
                (outdir / (src.stem + ".report.json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            notes = sum(t["notes"] for t in report["tracks"])
            print(f"[成功] {src.name} → {dst.name}：{len(report['tracks'])} 轨，{len(report['tracks']) and report['tracks'][0]['measures']} 小节，{notes} 个可见音符；回读校验通过。")
            ok += 1
        except Exception as exc:
            failed += 1
            print(f"[失败] {src.name}：{type(exc).__name__}: {exc}")
    print(f"完成：成功 {ok} 个，失败 {failed} 个。输出文件夹：{outdir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
