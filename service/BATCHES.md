# 服务端批次最终集合

现有 `/v1/auto/infer` 不变。批次入口位于 batches.py，融合位于 fusion.py。
本仓库没有远端 P2P 调度/节点回调实现；当前协调器使用同一 predictor 与 GPU 门锁逐片执行，
没有伪造远端节点结果。部署为单进程、单 worker；会话仅在内存中，重启丢失。
生产跨进程调度、持久化和按用户隔离需要另外接入，不能使用多个 uvicorn workers。

## 协议

所有接口均使用原有 `X-API-Key`。session_id 是客户端生成的批次唯一标识，
重用相同 ID 与相同 manifest/原图是幂等的，内容不同返回 409。
切片清单顺序不影响幂等判断。会话与切片 ID 使用 1–128 个 ASCII 字母、数字、下划线或连字符。

1. `POST /v1/auto/batches` multipart: `manifest` JSON 字符串，`original` 原图文件。
2. `PUT /v1/auto/batches/{session_id}/tiles/{tile_id}` multipart: `image` 切片。
3. `GET /v1/auto/batches/{session_id}` 查询进度。
4. `GET /v1/auto/batches/{session_id}/result` 获取冻结快照，未就绪返回 409。
5. `POST /v1/auto/batches/{session_id}/cancel` 请求取消。

manifest 示例：
```json
{"session_id":"image-001-run-1","width":120,"height":100,"tile_count":2,"score_threshold":0.5,"timeout_seconds":300,"tiles":[{"tile_id":"left","x":0,"y":0,"width":80,"height":100},{"tile_id":"right","x":40,"y":0,"width":80,"height":100}]}
```

PowerShell 联调示例。将上面的清单保存为 `manifest.json`，并准备对应尺寸的原图与 PNG 切片：

```powershell
$batchUrl = 'http://127.0.0.1:8000/v1/auto/batches'
$sessionUrl = "$batchUrl/image-001-run-1"
$auth = "X-API-Key: $env:P2PFORMER_API_KEY"
curl.exe -fsS -H $auth -F 'manifest=<manifest.json' -F 'original=@original.png' $batchUrl
curl.exe -fsS -H $auth -X PUT -F 'image=@right.png' "$sessionUrl/tiles/right"
curl.exe -fsS -H $auth -X PUT -F 'image=@left.png' "$sessionUrl/tiles/left"
curl.exe -fsS -H $auth $sessionUrl
# 查询返回 final=true 后再获取结果
curl.exe -fsS -H $auth "$sessionUrl/result"
```

切片的 width/height 是实际有效图像尺寸，不接收 padding、缩放或旋转。
服务端必须取得原图；不接受仅切片的拼接推断或任意服务器文件路径。
所有切片按 BGR 解码后逐像素验证为原图的声明区域；上传无损裁剪 PNG/TIFF。
如果原图是 JPEG，请从解码后的原图裁剪并保存 PNG，不要再次 JPEG 压缩。
不同批次的切片像素不匹配会拒绝；内容完全相同的区域在语义上不可区分。
重复上传同一 tile_id 不重新推理；像素变化返回 409。不存在公开的任意结果回调入口，
结果始终绑定创建该任务的会话与 tile_id，不能通过客户端注入其他批次结果。

最终结果形状示例（ID 为示意）：
```json
{"session_id":"image-001-run-1","status":"succeeded","received":2,"completed":2,"tile_count":2,"failures":{},"final":true,"protocol_version":"1.0","image":{"width":120,"height":100},"coordinate_space":"original_image_pixel","collection_mode":"replace_auto","fusion_version":"2","pending_review_count":0,"summary":{"polygon_count":1,"score_threshold":0.5},"polygons":[{"id":"building_<sha256-prefix>","points":[[50,20],[70,20],[70,50],[50,50]],"bbox_xywh":[50,20,20,30],"score":0.9,"score_cls":0.9,"tile_ids":["left","right"],"original_polygon_ids":["left/building_0001","right/building_0001"],"fusion_method":"quality_selection","review_status":"confirmed"}],"diagnostics":[]}
```

状态：running → finalizing → succeeded / partial_failed / cancelled / timed_out。
成功不表示模型与真实建筑百分之百一致，只表示几何验证通过、任务没有已知失败。
partial_failed 包含推理失败、无效几何或待人工确认候选。
取消/超时会产生现有结果的冻结快照，并列出缺失/未完成切片；迟到结果不再写入快照。
原生 GPU 调用无法安全中断，超时后门锁仍保持到实际推理结束。
finalizing 期间可请求取消。服务停止等待正在进行的重推，也不启动新的重推。
已验证的结果仍可返回，未解决候选保留待处理标记。轮询到 `final=true` 才能获取快照。

## 融合与人工处理

按 tile_id 排序映射局部点到原图 x/y，再按跨片真实几何重叠建立连通候选组。
内部切片边缘风险带内的点视为截断迹象，风险带为短边2%，至少2像素、最多16像素。
相邻切片的双截断轮廓也可成为候选，条件是轮廓间距 ≤1 像素且在真实共边上有至少 2 像素的连续几何支持。
组内包含同一切片的多个检测时进入人工复核。不同候选组的重推结果明显重叠时，双方也进入复核。
完整轮廓之间 IoU ≥0.8，或完整轮廓包含截断轮廓面积 ≥95%，且组内每个成员都满足证据时，
按完整性、置信度、面积、来源字典序确定性选优。
其他候选组在原图上依次加 50%、100%、200%（至少16像素）上下文重新调用同一模型；通过验证即停止，重复裁区跳过。
重新推理必须唯一覆盖候选组 ≥95%，面积不超过原组2倍（含边缘残片时放宽为8倍），
不能触及 ROI 内边界，也不能吞并组外检测。通过后一次替换全部来源。
这是一套保守的几何启发式，并非建筑语义身份的证明。

重推零轮廓、异常、多解或验证失败时，保留原始候选并标记 pending_review，
diagnostics 包含原因、来源与 ROI。不要把这些候选显示为已完成融合。
相邻独立建筑通常不进入同组；有歧义时保留并交人工确认。
无效几何不进入可渲染集合，诊断记录其来源。
稳定 ID 由 session_id 与排序后的来源 ID 哈希生成，不依赖返回顺序；跨批次不保证同 ID。

客户端接入：先创建批次，再上传全部切片，轮询进度；final=true 后获取 result，
原子替换当前 Auto 集合为 polygons，展示 pending_review 和 failures/diagnostics。
读取批次的 `session_id` 并与当前影像会话核对。批次响应使用独立的结果结构，
其 `image.width/height` 是整张原图的尺寸，可直接用于整图图层校验。
不要附加任何原始切片轮廓，也不要再执行跨片融合。用户编辑集合应由客户端另行保存。

## 配置与 Windows 验证

沿用 service/README.md 的模型、密钥、设备和 P2PFORMER_MAX_UPLOAD_MB。
新增请求项 timeout_seconds 默认300，范围1–3600秒。当前固定限制：32个会话（含终态），
每批最多4096片、原图最多6400万像素，每次ROI重推最多等待60秒，每组最多尝试3个裁区。
达到会话容量前应导出结果并重启；当前不提供持久化和自动淘汰。内存占用随原图及切片增加。
批次截止时间覆盖切片收集、初始推理及原图裁区重推等待。
每次重推也有独立的 60 秒等待上限。超时后的快照仍需要少量 CPU 时间整理已取得的结果。

PowerShell（已按仓库 README 准备模型运行环境）：
```powershell
python -m pip install -e .
python -m pip install -r requirements/service-tests.txt
python -m compileall -q service
python -B -m pytest -q -p no:cacheprovider -o addopts='' tests/test_service_api.py tests/test_batch_api.py tests/test_batch_fusion.py tests/test_service_startup.py
$env:P2PFORMER_API_KEY='replace-me'
$env:P2PFORMER_CONFIG='D:\models\model.py'
$env:P2PFORMER_CHECKPOINT='D:\models\weights.pth'
$env:P2PFORMER_DEVICE='cuda:0'
python -m service
```
不需要重训或更换模型；CPU协议测试不加载 checkpoint，不能代替真实模型现场验证。


## 排查画面上仍有残片或叠加

fusion_version=2 的结果增加 collection_mode="replace_auto" 和 pending_review_count。
终端 Batch finalized 日志包含最终轮廓数和待处理数。它只在批次终态生成时输出。
仅调用 POST /v1/auto/infer 不会进入批次融合，服务端也无法从单片内容推断原图位置。
客户端必须使用批次协议上传原图、清单和切片，并在 final=true 后整体替换 Auto 集合。
如果仍有多个 pending_review，检查 diagnostics.attempts：zero_predictions、
roi_boundary_truncation、overlaps_external_detection 等会指出失败证据。
服务端不会为了减少可见轮廓数量而隐藏未解决的候选。
本仓库没有客户端代码，新增批次接口不等于既有客户端已经改用该接口。

## 批次取证和回放

设置 `P2PFORMER_BATCH_DIAGNOSTICS_DIR` 可启用本机 JSONL 诊断，默认关闭。
每个批次独立文件，`P2PFORMER_BATCH_DIAGNOSTICS_MB` 默认 16 MiB/批。
达到上限时记录 `capacity_reached`，后续证据省略。服务不会自动清理历史文件，
请使用仅运维可访问的目录并按磁盘容量安排归档。正常 HTTP 响应保留摘要及来源，
详细坐标由本机文件提供。文件记录不含 API Key、权重路径或服务器异常栈。

终端始终输出批次过滤及待复核摘要。启用 JSONL 后，创建批次时终端显示该批文件路径。
文件名形如 `<session_id>-<随机后缀>.jsonl`。达到容量上限后，终端打印
`Batch evidence truncated`，文件末尾写入 `capacity_reached`，终端计数仍继续。
`batch_final.audit_summary` 和终端 `Batch contour audit` 分阶段计数。NMS 后预测、
切片和 ROI 输出轮廓、融合前来源、候选组和最终轮廓单位不同，不能相加或作为建筑数量。
ROI 验证通过的次数与最终发布的 ROI 轮廓数分别记录。被正常替换的来源单独计数。

`model_contour.model_index` 是本次推理内从 0 开始的观测序号，`input_polygon` 记录
实际分配的轮廓 ID。低分或坐标恢复被拒时没有轮廓 ID。原图 bbox 供检索，
其中模型阶段的 bbox 来自未裁剪的诊断坐标投影。原图坐标无法恢复或完全没有观察到
候选时，不能凭点或框定位。检测头实际生效的 NMS 配置写入 `detector_observation`。

按来源、最终 ID 或原图像素位置检索同一批次。坐标检索使用 bbox 相交作为候选条件。
未开审计、缺少记录和容量截断会显式提示。

```bash
python -m tools.query_batch_diagnostics "$P2PFORMER_BATCH_DIAGNOSTICS_DIR" --session "$SID" --source r00000_c00000/building_0001
python -m tools.query_batch_diagnostics "$P2PFORMER_BATCH_DIAGNOSTICS_DIR" --session "$SID" --final-id "$FINAL_ID"
python -m tools.query_batch_diagnostics "$P2PFORMER_BATCH_DIAGNOSTICS_DIR" --session "$SID" \
  --bbox 340 950 440 1040 --image /data/WHU_Large.tif --overlay /tmp/roof.png --output /tmp/roof.json
```

- `model_contour` 是模型返回的缩放后坐标，包括低分、坐标还原失败和已还原记录。
  已还原记录含单次推理内的轮廓 ID，可以与 tile_id 或 ROI 上的同名 ID 关联。
- `input_polygon` 使用切片或 ROI 局部像素坐标。`tile_geometry` 和 `roi_prediction`
  使用原图像素坐标，记录具体有效性原因及规范化证据。
- `inference_input` / `inference_output` 记录输入尺寸和输出数量，
  `roi_attempts` 记录关联来源及尝试结果。取消和超时后的迟到结果不改变已冻结快照。
- ROI 使用原图真实像素并复用单片 resize/坐标逆变换。每组最多三次，每次等待最多
  60 秒，且受批次截止时间、`P2PFORMER_BATCH_ROI_MAX_PIXELS`（默认 1048576）和
  `P2PFORMER_BATCH_ROI_MAX_CALLS`（默认 256）约束。原图外边界候选继续待复核。
- 跨片候选全部两两高度一致、来源不同、无显著邻楼竞争时可只发布一个
  `duplicate_footprint_pending_review` 代表，保存全部来源。身份合并与几何完整性分别判断。
  残片关系使用切边、可见区域 IoU 与局部覆盖率共同验证。

离线对比读取同一目录中的 `result_raw.json`、`manifest.json`、`WHU_Large.tif`，导出
逐组 JSON 和叠加图。历史 ROI 原始输出未知，离线工具只按已记录的失败类别模拟；
已经被拒的原始几何及未发布邻楼无法回放。

```bash
python -m tools.replay_batch_diagnostics compare /data/exported-batch /data/local-comparison
```

Linux 加载已有模型、设备和密钥配置后，先确保 GPU 有足够显存。安装回放工具使用的
`httpx`（或已有的 `requirements/service-tests.txt`），然后执行独立本地批次回放。
此 TIFF 为 80,882,057 字节，需将上传限额设为至少 78 MiB。

```bash
P2PFORMER_MAX_UPLOAD_MB=100 python -m tools.replay_batch_diagnostics rerun /data/exported-batch /data/gpu-replay
```

工具会创建新批次，在同一进程内调用正式批次入口，按原图解码结果裁切并无损编码 PNG，
导出新快照、清单和 JSONL。检查所有切片已完成、JSONL 无容量标记，并对照原快照按原图位置及
来源检查重复和邻楼。新批次的稳定 ID 会随 session_id 变化。

### 同片完整轮廓与局部轮廓并存

同一切片也可能预测出完整建筑及其内部残片。两者交集覆盖较小轮廓面积至少98%时，
服务端现在将它们纳入同一候选组；必须经原图ROI重推验证后，才一起替换为一个轮廓。
同片相邻且不互相包含的检测仍保留为独立建筑，跨片候选链也不能借一个大轮廓吞并它们。
重推失败时两个候选均标记 pending_review，诊断保留原因，不能声称已经自动融合成功。

判断重复在哪一层：检查 GET /v1/auto/batches/{session_id}/result 的 polygons。
如果响应中有两条对应检测，需检查服务端来源与 diagnostics；如果响应只有一条而画面两条，
客户端需要修复 Auto 集合的原子替换或旧图层/选择缓存清理。禁止追加原始单片结果，
也不要用客户端第二套几何融合掩盖服务端未解决的候选。

### 跨片几何拼接

`fusion_build="direct-containment-v1"` 标识直接包含选优版本。`fusion_paths` 给出
各路候选、尝试、验证通过、最终发布和决定原因计数。JSONL 的 `fusion_path`
事件关联组内来源及证据。完整重复按边界一致性、置信度和来源选优；
完整加残片先比较完整轮廓裁入残片切片后的可见形状，通过后以
`complete_fragment_selection` 发布原完整轮廓。该路径允许
`P2PFORMER_BATCH_BOUNDARY_TOLERANCE_PX` 配置边界测量误差，默认 3 像素，范围 (0, 4]。
误差只用于匹配，输出顶点不移动。切片范围从清单读取。

`P2PFORMER_BATCH_SMALLER_COVERAGE` 默认 0.93，允许 [0.9, 1]。
覆盖率取实际交集面积除以较小轮廓面积，之后仍检查来源和几何证据。
有裁切证据时允许少量局部边界偏差，以公共边界支持做补充验证。
缺少切边时，要求候选基本被包含（至少 98%），其外周至少 85% 与较完整轮廓外周
在配置的像素容差内相符，且无无法解释的外伸或竞争。G48 的高覆盖率本身不足以确认。
已确认的替换在 diagnostics 中保留双方覆盖率、IoU、面积、切边证据与被替代来源。

跨片互补轮廓首先验证内部切边。重叠切片比较公共区域的轮廓及双向延续，
相邻切片比较共边截线与边内一像素的局部轮廓。几何验证通过后以
`polygon_union` 发布一个外轮廓，原始来源只保留在其来源列表及诊断中。
普通重复择优为 `duplicate_selection`，可信原图重推为 `original_roi_reinference`。
已有切边选优及待复核方法保留。并集输出的 score/score_cls 来自同一条来源，
诊断记录该来源及各片分数，分数没有经过并集校准。

亚像素截线带和局部剖面只用于匹配，顶点不吸附，实际并集使用原始几何。
多分量及未解决的截线交给受限 ROI 流程。具有孔洞的并集保留原片并进入待复核，
因为当前外环协议无法表达孔洞。原图边界仍可能截断建筑，继续标记待复核。

开启批次 JSONL 后，`tile_geometry` 记录进入分组的原始点和切片范围，
`seam_match` 记录匹配及拒绝证据，`stitched_geometry` 记录并集外边界，
`publication` 记录最终发布或回退。在 Linux 使用上面的 `rerun` 命令采集新批次，
再对照原图检查接缝、来源退出情况和相邻建筑。

## 导出单建筑自交证据

使用对应批次的实际清单、审计、原图和可选的最终响应。原图默认整文件复制，使用
`--crop-only` 时只保留裁区、阶段图及原图元数据。输入裁区重新解码，分类为
`reconstructed`。审计版本 3 记录实际服务逆变换的点列和输入 BGR 像素哈希，
可检查重建像素是否与服务输入一致。模型内部解码中间态和归一化张量仍未观测。

```bash
python -m tools.collect_self_intersection_evidence list \
  --session-id "$SID" --audit "$AUDIT" --tile-id r00000_c00000

python -m tools.collect_self_intersection_evidence \
  --session-id "$SID" --source r00000_c00000/building_0038 --audit "$AUDIT" \
  --original "$ORIGINAL" --manifest "$MANIFEST" --runtime-log service-runtime.log
```

列表查询也可使用原图 `--point X Y` 或 `--bbox X0 Y0 X1 Y1`。导出输出一个唯一的
`diagnostics/self_intersection/<session_id>/case-*.zip` 路径。同目录里的解压文件含
`report.txt` 和 `case_manifest.json`。ROI 预测仅标记为上下文候选，触发来源不证明建筑身份。
运行日志只摘录已知格式的配置和批次终态字段。若历史审计已截断或缺少中间阶段，
报告会列出缺口。需要更完整记录时启用批次审计、重启服务后从 SHORTER 提交新批次，
再使用新的会话 ID 与实际提交清单导出。导出不会执行模型。

## 当前默认策略：overlap-roi-recovery-v1

本节覆盖上文旧证据策略的默认行为。P2PFORMER_BATCH_FUSION_POLICY默认overlap。
任何正面积交叠的有效原图多边形建立连通组；仅边线/点接触不归组。
连通关系传递，同片与跨片一致处理。按此定义，预测误差导致的微小真实交叠也会归组。
组内有未被内部切片边界风险带标记的轮廓，按面积、score、score_cls、来源字典序选一条；
即优先选择无截边候选，然后在这些候选中选择面积较大者，不再受旧匹配阈值限制。
组内全部有截边则直接取多边形并集。成功时组内全部原始来源由一条最终结果替换。
没有无截边代表且仍有内部截边时，孤立残片和并集都会尝试从上传原图裁区补推。
裁区沿截断方向加倍扩展，根据残片尺寸最多尝试三种尺度，仍适用上述像素、次数和时间预算。
补推使用批次阈值和相同的模型 Resize。对有轮廓的推理，JSONL 的
`model_contour` 记录实际模型输入尺寸和缩放比例。仅有原图外边界截断时保持待复核。
在原图像素坐标下，使用 1 像素测量带查找仍存在的直线截边，顶点保持原位。
候选须覆盖每份残片至少 90%，在原内部截边的缺失侧有局部延续，且远离人工裁区边缘。
发布前统一检查所有原结果和补推候选。只有覆盖其它待恢复组件至少 95%、
且也消除了其截边时，才可随同替换。竞争或独立轮廓冲突保留原结果。
无法用单外环表示的并集（例如有孔洞）仅输出一条待处理代表，并通过诊断和审计记录来源，
不把它标记为成功并集；需要完整原始几何时开启批次审计。无效输入几何依旧记录拒绝原因。
旧匹配阈值不参与正面积分组。`P2PFORMER_BATCH_BOUNDARY_TOLERANCE_PX` 同时用于补推跨边验证。
诊断 `roi_attempts`、`roi_prediction` 和 `overlap_component` 可按来源追踪候选验证和最终替换。
`detector_observation` 记录 NMS 后、请求阈值前的数量。零输出时无法区分 NMS 过滤与更早漏检。

响应包含fusion_build="overlap-roi-recovery-v1"、fusion_policy="overlap"，请在真实测试中核对。
旧证据引擎保留为显式选择：P2PFORMER_BATCH_FUSION_POLICY=evidence。
历史证据策略测试显式使用evidence，新默认策略由tests/test_overlap_policy.py及批次HTTP测试覆盖。

Linux在原service.env加载后明确设置并重启：
```bash
export P2PFORMER_BATCH_FUSION_POLICY=overlap
python -m service
```
Windows验证：
```powershell
python -B -m pytest -q -p no:cacheprovider -o addopts='' tests/test_overlap_policy.py tests/test_batch_api.py tests/test_batch_fusion.py tests/test_service_api.py tests/test_service_startup.py
```
合并规则变化后的真实模型效果仍需Linux重新提交完整批次验证，不能复用旧冻结结果。
