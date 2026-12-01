"""生成原创合成素材，并实测双模式图片及视频 API。"""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from fastapi.testclient import TestClient

from demo_week1 import _imwrite_unicode, _make_textured_poster
from vision.faiss_ingest import ingest_directory
from vision_web import create_app


def write_clip(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), 10.0, (480, 360))
    try:
        if not writer.isOpened():
            raise RuntimeError("当前 OpenCV 构建不能编码 VP8 WebM。")
        for frame in frames:
            for _ in range(5):
                writer.write(frame)
    finally:
        writer.release()


def main():
    root = Path(__file__).resolve().parent
    work = root / "demo_workspace" / "delivery"
    refs = work / "reference"
    refs.mkdir(parents=True, exist_ok=True)
    media = [_make_textured_poster(i, f"SCENE {i}", (32, 48, 60)) for i in range(10, 18)]
    ref_image = refs / "reference_poster.jpg"
    query_image = work / "query_poster.jpg"
    negative = work / "unrelated.jpg"
    _imwrite_unicode(ref_image, media[0])
    canvas = np.full((540, 960, 3), (24, 24, 28), dtype=np.uint8)
    canvas[90:450, 410:890] = cv2.flip(media[0], 1)
    _imwrite_unicode(query_image, canvas)
    noise = np.random.default_rng(999).integers(0, 256, (360, 480, 3), dtype=np.uint8)
    _imwrite_unicode(negative, noise)
    ref_video = refs / "reference_clip.webm"
    query_video = work / "query_clip.webm"
    negative_video = work / "unrelated.webm"
    write_clip(ref_video, media[:6])
    write_clip(query_video, [media[6], media[7], *[cv2.flip(frame, 1) for frame in media[1:5]], media[6]])
    write_clip(negative_video, [noise] * 4)
    index = work / "index"
    ingest_directory(refs, index, mode="rebuild", backend="fallback_cv", sample_fps=2.0, base_interval_sec=0)

    with TestClient(create_app(index)) as client:
        assert client.get("/").status_code == 200

        def call(query, reference=None, mode=None):
            files = {"query": (query.name, query.read_bytes())}
            if reference:
                files["reference"] = (reference.name, reference.read_bytes())
            params = {"mode": mode or ("targeted_compare" if reference else "smart_check")}
            start = perf_counter()
            reply = client.post("/api/vision/compare", files=files, data=params)
            print(f"{params['mode']} {query.name}: HTTP {reply.status_code}, {perf_counter() - start:.3f}s")
            return reply

        image = call(query_image, ref_image).raise_for_status().json()
        assert image["status"] == "completed" and image["boxes"] and image["visual_match_similarity"] > 45, image
        assert image["boxes"][0]["bbox_norm"][0] >= 0.35, image
        assert image["axis_scores"]["color_style"] is None, image
        assert call(query_image).raise_for_status().json()["boxes"]
        assert call(negative, ref_image).raise_for_status().json()["status"] == "no_match"
        assert call(query_image, ref_video).status_code == 422
        assert call(query_image, mode="targeted_compare").status_code == 422

        video = call(query_video, ref_video).raise_for_status().json()
        selected = max(video["segments"], key=lambda seg: seg["matched_frames"], default=None)
        assert selected and selected["start_sec"] == 1.0 and selected["end_sec"] == 2.5, video
        assert selected["reference_start_sec"] == 0.5 and selected["reference_end_sec"] == 2.0, video
        assert selected["matched_frames"] == 4 and selected["transform_hint"] == "水平镜像", video
        assert video["axis_scores"]["ai_face_swap_confidence"] is None, video
        assert call(query_video).raise_for_status().json()["segments"]
        assert call(negative_video, ref_video).raise_for_status().json()["status"] == "no_match"

    for name, result in [("image_result.json", image), ("video_result.json", video)]:
        (work / name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"验证通过，素材和真实结果已保存至 {work}")


if __name__ == "__main__":
    main()
