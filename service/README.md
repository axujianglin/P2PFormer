# P2PFormer SHORTER HTTP service

This module exposes the repository's existing single-image P2PFormer path as
the synchronous SHORTER SAMPoly protocol. The model is loaded once during
FastAPI startup. Requests are rejected with HTTP 503 while the single GPU slot
is occupied; there is no in-process queue and no asynchronous jobs API.

## Install and run

Install P2PFormer as described in the repository README, then install the
small service dependency set:

```bash
pip install -e .
pip install -r requirements/service.txt
```

Example Linux configuration:

```bash
export P2PFORMER_API_KEY='replace-with-a-secret'
export P2PFORMER_CONFIG='/opt/p2pformer/configs/p2pformer.py'
export P2PFORMER_CHECKPOINT='/opt/p2pformer/checkpoints/model.pth'
export P2PFORMER_MODEL_VERSION='whu-mix-r50-v1'
export P2PFORMER_DEVICE='cuda:0'
export P2PFORMER_HOST='127.0.0.1'
export P2PFORMER_PORT='8000'
export P2PFORMER_MAX_UPLOAD_MB='64'
python -m service
```

An empty API key is rejected by default. It can only be enabled explicitly
with `P2PFORMER_ALLOW_EMPTY_API_KEY=true`, which is intended for trusted local
development environments.

Run the isolated service tests (they use a mock predictor and do not load a
checkpoint):

```bash
pip install -r requirements/service-tests.txt
pytest -q -o addopts='' tests/test_service_api.py
```

## Requests

```bash
curl -sS -H 'X-Request-ID: health-001' \
  http://127.0.0.1:8000/health
```

```bash
curl -sS -H 'X-API-Key: replace-with-a-secret' \
  -H 'X-Request-ID: capabilities-001' \
  http://127.0.0.1:8000/v1/capabilities
```

```bash
curl -sS -X POST \
  -H 'X-API-Key: replace-with-a-secret' \
  -H 'X-Request-ID: infer-001' \
  -F 'image=@/data/tile.tif' \
  -F 'score_threshold=0.5' \
  http://127.0.0.1:8000/v1/auto/infer
```

The response always uses original-image pixel coordinates. TIFF georeference
metadata is intentionally ignored by this protocol.


批次最终融合协议见 [BATCHES.md](BATCHES.md)。原有同步接口行为保持兼容。

## 服务运行日志

激活现有模型环境、加载服务配置后，在 Linux 仓库根目录启动：

```bash
cd /home/xubo/PycharmProjects/P2PFormer
conda activate p2pformer
python -m service
```

启动器从代码位置定位仓库根目录，将服务进程的 stdout 和 stderr 同时写入终端和
`service-runtime.log`。Linux 上的文件为
`/home/xubo/PycharmProjects/P2PFormer/service-runtime.log`，Windows 上也写入对应仓库根目录。
每次成功取得日志锁后覆盖旧文件。测试后用 Ctrl+C 停止服务，再保存或上传日志。
同一日志路径仅支持一个服务实例和一个 Uvicorn worker。重复启动会报错。
`service-runtime.log.lock` 是持久存在的锁文件，正常退出后系统释放锁。

服务子进程先初始化 CUDA，再导入 HTTP 应用和原生几何及模型依赖。
`python -m service.app` 和直接 ASGI 导入仍可用，会绕过统一运行日志和 CUDA 预初始化。
详细批次 JSONL 继续由 `P2PFORMER_BATCH_DIAGNOSTICS_DIR` 和容量配置控制。

子进程启动时启用 Python faulthandler。转发器收到输出后立即刷新文件。
操作系统系统日志、绕开 stdout/stderr 的输出（如 Windows 调试器输出），以及崩溃前
尚在第三方缓冲区内的数据不在捕获范围内。强制杀死进程、断电时无法保证日志完整。
启动成功后仍需真实推理验证模型算子。
