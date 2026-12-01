"""检索并验证视频代表帧，从连续证据生成可复核的时间段。"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import cv2

from .matcher import _imread_unicode, verify_geometric_match
from .schemas import CompareMode, ReferenceMetaRecord, VideoAxisScores, VideoDetectionPayload, VideoSegmentItem
from .video_frame_extractor import extract_video_keyframes


@dataclass
class FrameMatch:
    query_sec: float
    reference: ReferenceMetaRecord
    reference_sec: float
    score: float
    mirrored: bool


def _reference_image(record: ReferenceMetaRecord):
    if record.frame_path:
        image = _imread_unicode(record.frame_path)
        if image is not None:
            return image
    # 老索引未保存关键帧路径时，按元数据中的参考时间从原文件读取。
    capture = cv2.VideoCapture(record.file_path)
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, (record.frame_timestamp_sec or 0) * 1000)
        ok, image = capture.read()
        return image if ok else None
    finally:
        capture.release()


def _continuous_runs(matches: list[FrameMatch], max_gap: float) -> list[list[FrameMatch]]:
    runs: list[list[FrameMatch]] = []
    for hit in matches:
        run = runs[-1] if runs else []
        if run:
            last = run[-1]
            query_gap = hit.query_sec - last.query_sec
            ref_gap = hit.reference_sec - last.reference_sec
            if (
                hit.reference.sha256 == last.reference.sha256
                and hit.mirrored == last.mirrored
                and 0 < query_gap <= max_gap
                and ref_gap > 0
                and abs(ref_gap - query_gap) <= max(0.35, query_gap * 0.35)
            ):
                run.append(hit)
                continue
        runs.append([hit])
    return [run for run in runs if len(run) >= 2]


def detect_video(
    query_path, extractor, store, *, task_id: str, mode: CompareMode = "smart_check",
    sample_fps: float = 2.0, top_k: int = 5, recall_threshold: float = 0.45,
) -> VideoDetectionPayload:
    store.verify_extractor_compatibility(extractor)
    refs = {rec.sha256 for rec in store.records if rec.media_type == "video"}
    scope = "用户提供的参考视频" if mode == "targeted_compare" else f"本地视觉底库（{len(refs)} 个参考视频）"
    records = store.records

    @lru_cache(maxsize=32)
    def load_reference(vector_id: int):
        return _reference_image(records[vector_id])

    with TemporaryDirectory(prefix="zhiheng_frames_") as work:
        video = extract_video_keyframes(query_path, work, sample_fps=sample_fps, base_interval_sec=0)
        frames = video.sampled_frames
        hits: dict[str, list[FrameMatch]] = {}
        for frame in frames:
            image = _imread_unicode(frame.frame_path)
            if image is None:
                raise ValueError("无法读取待检视频关键帧。")
            candidates: dict[int, tuple[ReferenceMetaRecord, float]] = {}
            for vector in extractor.extract_multi_view_from_bgr(image).values():
                for record, similarity in store.search(vector, top_k, media_type="video"):
                    if similarity >= recall_threshold and (
                        record.vector_id not in candidates or similarity > candidates[record.vector_id][1]
                    ):
                        candidates[record.vector_id] = record, similarity
            verified: dict[str, FrameMatch] = {}
            for record, similarity in sorted(candidates.values(), key=lambda item: -item[1])[:top_k]:
                reference_sec = record.frame_timestamp_sec
                if reference_sec is None or record.sha256 in verified:
                    continue
                reference = load_reference(record.vector_id)
                if reference is None:
                    raise ValueError(f"无法读取参考视频关键帧：{record.title}")
                ok, inliers, ratio, _, orientation = verify_geometric_match(image, reference)
                if ok and ratio >= 0.25:
                    score = (min(similarity, 1.0) + min(inliers / 40, 1.0)) / 2
                    verified[record.sha256] = FrameMatch(
                        frame.timestamp_sec, record, reference_sec, score, orientation == "hflip"
                    )
            for source, hit in verified.items():
                hits.setdefault(source, []).append(hit)

    # 相邻证据应来自相邻采样点，且参考时间以相近速率前进。
    max_gap = max(
        (b.timestamp_sec - a.timestamp_sec for a, b in zip(frames, frames[1:])),
        default=1 / sample_fps,
    ) + 0.02
    runs = sorted(
        (run for source_hits in hits.values() for run in _continuous_runs(source_hits, max_gap)),
        key=lambda run: (run[0].query_sec, run[0].reference.title),
    )
    segments = []
    for number, run in enumerate(runs, 1):
        start, end = run[0], run[-1]
        score = round(mean(hit.score for hit in run), 4)
        segments.append(VideoSegmentItem(
            id=f"{number:02d}", start_sec=start.query_sec, end_sec=end.query_sec,
            reference_start_sec=start.reference_sec, reference_end_sec=end.reference_sec,
            dimension="画面直接搬运", label="疑似视频画面复用", score=score,
            attention_level="focus" if score >= 0.78 else "moderate",
            transform_hint="水平镜像" if start.mirrored else None,
            fact_description=f"{len(run)} 个相邻采样时点通过局部几何验证，参考视频时间顺序一致。",
            source_ref=f"{start.reference.title} (ID: {start.reference.source_id})",
            keyframe_time_sec=start.query_sec, matched_frames=len(run),
            evidence_note="时间段端点对应通过验证的采样时点。核验原片可进一步确认复用范围。",
        ))
    axes = VideoAxisScores()
    axes.dimension_status["direct_footage_reuse"] = "detected"
    if segments:
        axes.direct_footage_reuse = round(max(seg.score for seg in segments) * 100, 1)
    return VideoDetectionPayload(
        task_id=task_id, file_name=Path(query_path).name, reference_scope=scope,
        model_signature=extractor.signature, duration_sec=video.duration_sec,
        mode=mode, status="completed" if segments else "no_match", axis_scores=axes,
        segments=segments, analysis_tags=["疑似视频画面复用"] if segments else [],
        sampled_frame_count=len(frames), coverage_end_sec=video.coverage_end_sec,
        summary_note="已输出经采样帧验证的画面复用线索。" if segments else "当前参考范围内未发现符合连续性要求的画面匹配。",
    )
