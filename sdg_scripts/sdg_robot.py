# 修正版：渲染 Franka 机器人并输出 RGB + 语义分割图
#
# 原 sdg_robot.py 没有输出的原因（运行日志中实际报错）：
#   1. add_reference_to_stage() 的关键字是 prim_path，原脚本写成 prim
#      → TypeError: got an unexpected keyword argument 'prim'，脚本立即中断
#   2. world 从未定义就调用 world.reset() → NameError（即使修了第 1 条也会崩）
#   3. Isaac Sim 4.5 的 Franka 资产路径是 /Isaac/Robots/Franka/franka.usd，
#      原路径 /Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd 在 4.5 中不存在（404）
#   4. 相机 (100,100,100) 看向 (30,0,50)，而机器人只有约 1 米高、位于原点，根本拍不到
#   5. 没有给机器人打语义标签，语义分割图会是空的
# 另外：异常被 Kit 吞进内部日志、进程仍以退出码 0 结束，所以表面上"没有任何输出"。

from isaacsim.simulation_app import SimulationApp

simulation_app = SimulationApp({"headless": True,
                                "width": 512,
                                "height": 512,
                                "extra_args": ["--/app/vulkan=false"]})  # 强制 D3D12 渲染后端，否则会走 Vulkan 并在启动阶段崩溃

import os
import omni.replicator.core as rep
import omni.usd
from pxr import Semantics, Usd, UsdGeom

from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.nucleus import get_assets_root_path


def main():
    stage = omni.usd.get_context().get_stage()

    # 先建物理世界：world.reset() 会初始化物理场景并播放时间轴
    world = World()

    # 加载机器人（Isaac Sim 4.5 的资产路径）
    robot_usd_path = get_assets_root_path() + "/Isaac/Robots/Franka/franka.usd"
    robot_prim = "/World/Robot"
    print(f"[info] robot usd: {robot_usd_path}")
    add_reference_to_stage(usd_path=robot_usd_path, prim_path=robot_prim) 

    # 包装成可控的关节体
    robot = SingleArticulation(prim_path=robot_prim, name="franka")
    world.reset()
    robot.initialize()

    # 给机器人所有 Mesh 打语义标签，语义分割图才有内容
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_prim)):
        if prim.IsA(UsdGeom.Mesh):
            sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
            sem.CreateSemanticTypeAttr().Set("class")
            sem.CreateSemanticDataAttr().Set("robot")

    # 地面 + 光源（没有光源渲染的图片是黑的）
    rep.create.plane(scale=10, position=(0, 0, 0), semantics=[("class", "ground")])
    rep.create.light(light_type="Dome", intensity=1500, position=(0, 0, 200))

    # 相机贴近机器人拍摄
    camera = rep.create.camera(position=(1.8, 1.8, 1.3), look_at=(0, 0, 0.5))

    # 创建 Render Product(分辨率 512 x 512)
    rp = rep.create.render_product(camera, (512, 512))

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_sdg_robot_output")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[info] output dir:{out_dir}")

    # 初始化磁盘后端
    backend = rep.backends.get("DiskBackend")
    backend.initialize(output_dir=out_dir)

    # 初始化 BasicWriter，启用 rgb 和 semantic_segmentation
    writer = rep.writers.get("BasicWriter")
    writer.initialize(
        backend=backend,
        rgb=True,
        semantic_segmentation=True,
        colorize_semantic_segmentation=True,    # 输出彩色语义图，便于肉眼检查
    )
    writer.attach(rp)

    # 触发采集，同步等待完成（只采一帧）
    rep.orchestrator.run(num_frames=1)
    rep.orchestrator.wait_until_complete()

    # 清理资源
    writer.detach()
    rp.destroy()

    print(f"采集完成，结果已存入:{out_dir}")


try:
    main()
finally:
    # 无论成功失败都关闭 Kit，避免进程残留
    simulation_app.close()
