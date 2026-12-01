# 知衡 · 成员 B 视觉比对模块

接收图片或视频，输出可定位、可复核的画面匹配证据。模块提供 Python 调用入口、命令行、本地 HTTP API、可操作的演示工作台，以及供主站接入的 React 组件。

## 本地演示

在仓库根目录执行以下命令，建议使用 Python 3.10 或更高版本。

```powershell
python -m pip install -r backend/requirements.txt httpx
python backend/demo_delivery.py
python backend/vision_cli.py serve --index backend/demo_workspace/delivery/index
```

浏览器打开 `http://127.0.0.1:8765/`，接口文档在 `http://127.0.0.1:8765/docs`。演示脚本生成的所有素材位于 `backend/demo_workspace/delivery/`。

保持启动服务的终端运行。如果网页显示「无法连接比对服务」，检查终端是否还在运行，并从上面的 HTTP 地址重新进入。直接双击 HTML 时，页面会提供本机工作台入口。若使用 `--port` 更改了端口，请用对应的 HTTP 地址打开。

| 演示 | 待检文件 | 定向对比时的参考文件 | 预期现象 |
|---|---|---|---|
| 图片局部重合 | `query_poster.jpg` | `reference/reference_poster.jpg` | 待检图右侧出现匹配框 |
| 视频镜像复用 | `query_clip.webm` | `reference/reference_clip.webm` | 点击时间轴定位待检 1.00 秒、参考 0.50 秒 |
| 无匹配 | `unrelated.jpg` | `reference/reference_poster.jpg` | 提示当前参考范围未匹配 |

切换到智能自查后，只上传待检文件即可使用生成的底库。真实视频结果在 `backend/sample_outputs/real_video_match.json`。`sample_image_result.json` 和 `sample_video_result.json` 是旧版界面占位数据。

## 自有素材

```powershell
python backend/vision_cli.py ingest "参考素材目录" "索引目录"
python backend/vision_cli.py compare "待检文件.mp4" --index "索引目录" --output result.json
python backend/vision_cli.py compare "待检图片.jpg" --reference "指定参考.jpg" --output result.json
python backend/vision_cli.py serve --index "索引目录"
```

默认采用 OpenCV 特征，可在子命令前加 `--backend auto`、`--backend clip` 或 `--backend resnet`。需要先安装相应的可选依赖，入库与查询必须使用相同的实际模型签名。原图和视频关键帧用于二次验证，索引与素材目录应一并保留。升级旧索引时建议用 `ingest … --rebuild` 重新入库，让视频参考帧采用新采样策略。

产品能力、算法取舍和联调字段见 [产品与交付说明](docs/vision_delivery.md)。
