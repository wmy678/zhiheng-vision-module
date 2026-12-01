"""B 模块的共用入口，供命令行、演示页和团队后端调用。"""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from .faiss_ingest import IMAGE_EXTS, VIDEO_EXTS, VisualVectorStore, ingest_directory
from .feature_extractor import ImageFeatureExtractor
from .matcher import VisualImageDetector
from .video_matcher import detect_video


def media_type(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    raise ValueError(f"不支持的媒体扩展名：{ext or '无'}")


class VisionService:
    def __init__(self, backend: str = "fallback_cv"):
        self.extractor = ImageFeatureExtractor(backend=backend)

    def compare(self, query, *, reference=None, index_dir=None, reference_name=None):
        query = Path(query)
        kind = media_type(query)
        if not query.is_file():
            raise ValueError("找不到待检文件。")
        if (reference is None) == (index_dir is None):
            raise ValueError("请指定一个参考文件或一个底库目录。")
        if reference is None:
            index_dir = Path(index_dir)
            if not (index_dir / "index_manifest.json").is_file():
                raise ValueError("底库尚未建立，请先执行 ingest。")
            return self._compare(query, kind, index_dir, "smart_check")

        reference = Path(reference)
        if not reference.is_file() or media_type(reference) != kind:
            raise ValueError("参考文件必须存在，并与待检文件属于同一模态。")
        with TemporaryDirectory(prefix="zhiheng_target_") as work:
            work = Path(work)
            source = work / "reference"
            source.mkdir()
            copyfile(reference, source / reference.name)
            temporary_index = work / "index"
            ingest_directory(
                source, temporary_index, mode="rebuild", extractor=self.extractor,
                sample_fps=2.0, base_interval_sec=0,
            )
            return self._compare(query, kind, temporary_index, "targeted_compare", reference_name)

    def _compare(self, query, kind, index_dir, mode, reference_name=None):
        store = VisualVectorStore(index_dir, dim=self.extractor.dim)
        store.load(extractor=self.extractor)
        if not any(rec.media_type == kind for rec in store.records):
            raise ValueError("当前参考范围没有对应模态的素材。")
        if reference_name and mode == "targeted_compare":
            for rec in store.records:
                rec.title = reference_name
        task_id = uuid4().hex
        if kind == "video":
            return detect_video(query, self.extractor, store, task_id=task_id, mode=mode)
        result = VisualImageDetector(self.extractor, store, recall_threshold=0.45).detect_image(
            query, task_id=task_id, mode=mode,
        )
        if mode == "targeted_compare":
            result.reference_scope = "用户提供的参考图片"
        return result
