import omni.replicator.core as rep
import omni.usd
from pxr import Semantics, UsdGeom

# 获取当前 stage
stage = omni.usd.get_context().get_stage()

# 创建立方体
cube = rep.create.cube(position=(0,0,50), scale=20)

# 创建球体
sphere = rep.create.sphere(position=(60,0,50),scale=20)

# 给立方体打语义标签
cube_prim = stage.GetPrimAtPath("/Replicator/Cube") # 路径可能因版本而异，可用 rep.get.prim_at_path 确认
sem = Semantics.SemanticsAPI.Apply(cube_prim, "Semantics")
sem.CreateSemanticTypeAttr().Set("class")
sem.CreateSemanticDataAttr().Set("cube")

# 给球体打语义标签
sphere_prim = stage.GetPrimAtPath("/Replicator/Sphere")
sem_s = Semantics.SemanticsAPI.Apply(sphere_prim, "Semantics")
sem_s.CreateSemanticTypeAttr().Set("class")
sem_s.CreateSemanticDataAttr().Set("sphere")

# 创建相机
camera = rep.crate.camera(position=(100,100,100), look_at=(30,0,50))

# 创建 Render Product(分辨率 512 x 512)
rp = rep.create.render_product(camera, (512, 512))

import os
out_dir = os.path.join(os.getcwd(), "_week7_sdg_output")
os.makedirs(out_dir, exist_ok=True)

# 初始化磁盘后端
backend = rep.backends.get("DiskBackend")
backend.initialize(output_dir=out_dir)

# 初始化 BasicWriter ，启用 rgb 和 semantic_segmentation
writer = rep.writers.get("BasicWriter")
writer.initialize(
    backend=backend,
    rgb=True,
    semantic_segmentation=True,
    colorize_semantic_segmentation=True,    # 输出彩色语义图，便于肉眼检查
)
writer.attach(rp)

import asyncio

async def capture():
    await rep.orchestrator.step_async()
    await rep.orchestrator.wait_until_complete_async()
    
asyncio.ensure_future(capture())

# 清理资源
writer.detach()
rp.destroy()
