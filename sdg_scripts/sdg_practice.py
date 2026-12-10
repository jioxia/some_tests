# 1) 先启动 Kit / Isaac Sim 运行时，再做任何 omni.* / isaacsim.* 的高级 import
from isaacsim.simulation_app import SimulationApp

simulation_app = SimulationApp({"headless": True, 
                                "width": 512, 
                                "height": 512,                                       
                                "extra_args": ["--/app/vulkan=false"]})  # 关键：强制 D3D12 渲染后端，否则会走 Vulkan 并在启动阶段崩溃

import omni.replicator.core as rep
import omni.usd
from pxr import Semantics, UsdGeom

# 获取当前 stage
stage = omni.usd.get_context().get_stage()

# 创建立方体、球体同时打上语义标签((语义类型， 语义值))
cube = rep.create.cube(position=(0,0,50), scale=20, semantics=[("class", "cube")])
sphere = rep.create.sphere(position=(60,0,50),scale=20, semantics=[("class", "sphere")])

# 拿到真实 prim 路径，便于调试
cube_prim = cube.get_output_prims()["prims"][0] # 路径可能因版本而异，可用 rep.get.prim_at_path 确认
sphere_prim = sphere.get_output_prims()["prims"][0]
print(f"[info] cube prim :{cube_prim}\n[info] sphere prim :{sphere_prim}")

# 打光，没有光源渲染的图片是黑的
rep.create.light(light_type="Dome", intensity=1500, position=(0,0,200))

# 创建相机
camera = rep.create.camera(position=(100,100,100), look_at=(30,0,50))

# 创建 Render Product(分辨率 512 x 512)
rp = rep.create.render_product(camera, (512, 512))

import os
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_week7_sdg_output")
os.makedirs(out_dir, exist_ok=True)
print(f"[info] output dir:{out_dir}")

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

# 触发采集，同步等待完成
rep.orchestrator.run(num_frames=1)  # 只采一帧，不设置 num 会一直写
rep.orchestrator.wait_until_complete()  # 等待写入完成再关闭

# 清理资源
writer.detach()
rp.destroy()

print(f"采集完成，结果已存入:{out_dir}")
simulation_app.close()