"""本地演示及联调 API。默认由 CLI 绑定到回环地址。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from vision.schemas import CompareMode, ImageDetectionPayload, VideoDetectionPayload
from vision.service import VisionService, media_type

MAX_FILE_BYTES = 100 * 1024 * 1024


def _save(upload: UploadFile, folder: Path) -> tuple[Path, str]:
    name = Path((upload.filename or "").replace("\\", "/")).name
    media_type(name)
    suffix = Path(name).suffix.lower()
    path = folder / ("input" + suffix)
    folder.mkdir()
    count = 0
    with path.open("wb") as stream:
        while chunk := upload.file.read(1024 * 1024):
            count += len(chunk)
            if count > MAX_FILE_BYTES:
                raise HTTPException(413, "单个文件最大 100 MiB。")
            stream.write(chunk)
    if not count:
        raise ValueError("上传的文件为空。")
    return path, name


def create_app(index_dir: Path | None = None, backend: str = "fallback_cv") -> FastAPI:
    app = FastAPI(title="知衡 B · 视觉比对", version="0.4.0")
    service = VisionService(backend)
    worker = Lock()

    @app.get("/", include_in_schema=False)
    def workbench():
        return FileResponse(Path(__file__).resolve().parents[1] / "frontend" / "demo" / "vision_workbench.html")

    @app.post("/api/vision/compare", response_model=ImageDetectionPayload | VideoDetectionPayload)
    def compare(
        query: UploadFile = File(...),
        mode: CompareMode = Form(...),
        reference: UploadFile | None = File(None),
    ):
        targeted = mode == "targeted_compare"
        if targeted != (reference is not None):
            raise HTTPException(422, "定向对比须上传参考文件，智能自查只上传待检文件。")
        if not targeted and index_dir is None:
            raise HTTPException(422, "当前服务未配置自查底库。")
        try:
            with TemporaryDirectory(prefix="zhiheng_upload_") as work:
                root = Path(work)
                query_path, query_name = _save(query, root / "query")
                reference_path, reference_name = _save(reference, root / "reference") if reference else (None, None)
                with worker:
                    result = service.compare(
                        query_path, reference=reference_path, reference_name=reference_name,
                        index_dir=None if targeted else index_dir,
                    )
                result.file_name = query_name
                return result
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    return app
