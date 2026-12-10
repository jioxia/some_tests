"""Basic SDG workflow with scene creation, asset placement, randomization, and data capture.

Boxes are randomized and simulated with physics before each capture.

=========================================================================
官方示例 physics_settling —— Isaac Sim 5.x 原版代码（学习参考，附注释）
=========================================================================
本文件 = SDG Workflow 官方教程 "physics_settling" 示例的 5.x 原版，保留原逻辑不动，
仅补充注释：参数说明、关键流程，以及在 Isaac Sim 4.5 上运行的隐患（以 [隐患] 标注）。

重要隐患（整体）：
  * 本文件按 5.x API 编写（Replicator functional 新接口等），在本机 Isaac Sim 4.5
    （Replicator 1.11）上直接运行会"静默失败"：异常被 Kit 吞掉、进程以退出码 0
    结束，最终没有任何输出目录/图像。
  * 4.5 上验证可用的移植版见 git 提交 72f1038：
        git show 72f1038:sdg_workflow_example/physics_settling.py
    其脚本头部完整记录了 7 类根因（本文件对应位置也有 [隐患] 标注）。

工作流概览（run_workflows）：
  同一套场景构建逻辑跑两遍——
  1) render 模式：掉落过程逐帧渲染（timeline.play + simulation_app.update），
     输出到 _out_workflow_01_render/；
  2) physics_only 模式：掉落过程只推进物理、不渲染（SimulationManager.step），
     只在最终姿态截帧，输出到 _out_workflow_01_physics/。
"""

import math
import os
from typing import Any

# 启动配置 - 必须先导入 SimulationApp 并实例化，之后才能导入 omni/isaacsim 模块
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True,
                                "width": 512,
                                "height": 512,
                                "extra_args": ["--/app/vulkan=false"]})  # 强制 D3D12 渲染后端，否则会走 Vulkan 并在启动阶段崩溃
# [隐患] headless 下 Kit 会吞掉未捕获的 Python 异常（进程退出码仍为 0），
#        排查"运行了没输出"问题时必须翻 log 里的 Traceback，不能只看退出码。

import argparse

import carb
import carb.settings
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.storage.native import get_assets_root_path
from pxr import Usd, UsdGeom, UsdPhysics

# ============================== 全局参数 ==============================
NUM_CAPTURES = 5            # 默认采集帧数（render / physics_only 两种模式各自采集这么多张）
RESOLUTION = (1280, 720)    # 渲染分辨率（BasicWriter 输出的 RGB/语义图像尺寸）
RT_SUBFRAMES = 8            # 每帧渲染的子帧数；太低会导致 ghosting 等低质量伪影
NUM_DROP_BOXES = 10         # 掉落的箱子数量（初始从托盘上方一起释放）
NUM_SIMULATION_FRAMES = 75  # 每次掉落物理仿真的步数（默认 60Hz → 约 1.25s 落定时间窗）
NUM_PRIM_DISTRACTORS = 5    # 每种干扰物的数量（cube/sphere/cylinder/cone 各 5 个）
ENV_URL = "/Isaac/Environments/Grid/default_environment.usd"  # 基础场景（带地面的 Grid 环境）

parser = argparse.ArgumentParser()
parser.add_argument("--num-captures", type=int, default=NUM_CAPTURES, help="Number of SDG captures per workflow run.")
args, _ = parser.parse_known_args()


def randomize_distractors(prims: list[Any], rng: Any) -> None:
    """Randomize small distractors on a loose ring around the pallet.

    Args:
        prims: Distractor prims to reposition, rotate, scale, and recolor.
        rng: Replicator random generator that supplies deterministic samples.
    """
    # 重要内容：干扰物在托盘周围的"松散圆环"上随机摆放——
    #   方位角 0~2π、半径 0.9~1.4m、高度 0.15~0.45m，再随机旋转/缩放/上色。
    #   它们只是视觉干扰项（打 distractor 语义标签），不参与盒子堆叠物理。
    # [隐患] rep.functional.modify.pose / randomizer.display_color 是 5.x 的
    #        Replicator 新 functional 接口；4.5（Replicator 1.11）没有这些接口。
    count = len(prims)
    angles = rng.generator.uniform(0.0, 2.0 * math.pi, count)
    radii = rng.generator.uniform(0.9, 1.4, count)
    heights = rng.generator.uniform(0.15, 0.45, count)
    positions = [
        (float(radius * math.cos(angle)), float(radius * math.sin(angle)), float(height))
        for angle, radius, height in zip(angles, radii, heights)
    ]
    rotations = rng.generator.uniform((0.0, 0.0, 0.0), (45.0, 45.0, 360.0), size=(count, 3)).tolist()
    scales = rng.generator.uniform(0.1, 0.2, count).tolist()
    rep.functional.modify.pose(
        prims,
        position_value=positions,
        rotation_value=rotations,
        scale_value=scales,
    )
    rep.functional.randomizer.display_color(prims, rng=rng)


def randomize_dome_light(dome_light: Any, texture_urls: list[str], rng: Any) -> None:
    """Randomize the dome light texture and intensity.

    Args:
        dome_light: Dome-light prim whose attributes should be randomized.
        texture_urls: Candidate HDR texture URLs from which to select.
        rng: Replicator random generator that selects the texture and intensity.
    """
    # 重要内容：HDR 天空纹理 + 强度（500~900）每次采集都重新随机，用于光照域随机化。
    # [隐患] rep.functional.modify.attribute 同样是 5.x 接口，4.5 不存在。
    texture_url = texture_urls[int(rng.generator.integers(0, len(texture_urls)))]
    intensity = float(rng.generator.uniform(500.0, 900.0))
    rep.functional.modify.attribute(dome_light, "inputs:texture:file", texture_url)
    rep.functional.modify.attribute(dome_light, "inputs:intensity", intensity)


def randomize_pallet(pallet: Any, materials: list[Any], rng: Any) -> None:
    """Randomize the pallet material.

    Args:
        pallet: Pallet prim whose material binding should be changed.
        materials: Candidate materials from which to select.
        rng: Replicator random generator that selects the material.
    """
    # 重要内容：从预先创建的 5 个随机 OmniPBR 材质中选一个绑定到托盘（外观域随机化）。
    # [隐患] rep.functional.modify.material 为 5.x 接口。
    material = materials[int(rng.generator.integers(0, len(materials)))]
    rep.functional.modify.material(pallet, material)


def randomize_camera(camera: Any, look_at: Any, rng: Any) -> None:
    """Randomize the camera pose while keeping it aimed at the target.

    Args:
        camera: Camera prim to place on a randomized orbit.
        look_at: World-space target toward which to orient the camera.
        rng: Replicator random generator that samples the camera pose.
    """
    # 重要内容：相机在目标周围 2.6~3.4m 的小轨道上随机取方位角，
    #   高度 1.4~2.2m，look_at 始终对准目标（up 轴 = +Z），保证每帧视角不同。
    # [隐患] modify.pose(look_at=..., write_to_usd=True) 是 5.x 接口；
    #        4.5 移植版改为手写朝向矩阵写入 xformOp:transform。
    theta = float(rng.generator.uniform(0.0, 2.0 * math.pi))
    radius = float(rng.generator.uniform(2.6, 3.4))
    position = (
        radius * math.cos(theta),
        radius * math.sin(theta),
        float(rng.generator.uniform(1.4, 2.2)),
    )
    rep.functional.modify.pose(
        camera,
        position_value=position,
        look_at_value=look_at,
        look_at_up_axis=(0, 0, 1),
        write_to_usd=True,
    )


def randomize_boxes(boxes: list[Any], start_height: float, rng: Any) -> None:
    """Randomize box poses before dropping them onto the pallet.

    Args:
        boxes: Rigid box prims to arrange above the pallet.
        start_height: World-space height assigned to the first box.
        rng: Replicator random generator that samples lateral offsets and rotations.
    """
    # 重要内容：箱子从空中释放时的初始姿态——横向 ±0.4m、起始高度 start_height
    #   （每箱再 +0.2m 错开防止出生即重叠）、俯仰/横滚 0~15°、偏航 0~360°，
    #   随后交给物理自由落体落定。
    # [隐患] 除 functional.modify 接口不存在外，4.5 还有深层坑：暂停状态下仅改写
    #        USD 位姿不会同步进 PhysX（恢复 play 也不生效），"重掉落"等于没发生；
    #        移植版改用张量 API RigidBodyView.set_transforms() 直接把刚体传送到位。
    for i, box in enumerate(boxes):
        lateral_range = 0.4
        height = start_height + 0.2 * i
        tilt_range = 15.0
        rep.functional.modify.pose(
            box,
            position_value=(
                float(rng.generator.uniform(-lateral_range, lateral_range)),
                float(rng.generator.uniform(-lateral_range, lateral_range)),
                height,
            ),
            rotation_value=(
                float(rng.generator.uniform(0.0, tilt_range)),
                float(rng.generator.uniform(0.0, tilt_range)),
                float(rng.generator.uniform(0.0, 360.0)),
            ),
            write_to_usd=True,
        )


def run_workflow(*, physics_only: bool, num_captures: int) -> None:
    """Run the pallet drop SDG workflow.

    When ``physics_only`` is ``True``, simulation steps during box drops use
    ``SimulationManager.step()`` and intermediate frames are not rendered.

    Args:
        physics_only: Whether to suppress rendering while the boxes settle.
        num_captures: Number of randomized, settled scenes to capture.
    """
    # 重要内容：physics_only=True 时用 SimulationManager.step() 推进物理、跳过中间帧
    #   渲染；False 时 timeline.play() + 每帧 simulation_app.update() 边渲染边落。
    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        carb.log_error("[SDG] Could not resolve assets root path; aborting.")
        return

    # Load stage.
    env_path = assets_root_path + ENV_URL
    omni.usd.get_context().open_stage(env_path)
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        carb.log_error(f"[SDG] Failed to open stage: '{env_path}', exiting.")
        return

    # Disable automatic capture so only explicit `step()` calls write frames.
    rep.orchestrator.set_capture_on_play(False)

    # Set DLSS to Quality mode to reduce low-resolution SDG rendering artifacts.
    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)

    # Seed the functional randomizer so re-running the script is reproducible.
    # [隐患] 4.5 中独立使用 rep.rng.ReplicatorRNG 时内部 generator 恒为 None，
    #        后面所有 rng.generator.xxx 调用会抛 AttributeError；
    #        移植版改用 numpy.random.default_rng(seed=42) 保持逐次可复现。
    rng = rep.rng.ReplicatorRNG(seed=42)
    timeline = omni.timeline.get_timeline_interface()
    if physics_only:
        # 纯物理模式：提前初始化物理，后续用 SimulationManager.step() 分步推进
        SimulationManager.initialize_physics()

    # Create a dome light which will be randomized by texture and brightness.
    # [隐患] rep.functional.create.* 全部是 5.x 接口（xform/scope/dome_light/
    #        reference/material/create_batch/camera...），4.5 需用 pxr USD API 重建。
    rep.functional.create.xform(name="SDG")
    rep.functional.create.scope(name="Lights", parent="/SDG")
    dome_texture_urls = [
        assets_root_path + "/NVIDIA/Assets/Skies/Indoor/autoshop_01_4k.hdr",
        assets_root_path + "/NVIDIA/Assets/Skies/Indoor/carpentry_shop_01_4k.hdr",
        assets_root_path + "/NVIDIA/Assets/Skies/Indoor/wooden_lounge_4k.hdr",
    ]
    dome_light = rep.functional.create.dome_light(
        texture=dome_texture_urls[0],
        intensity=700,
        parent="/SDG/Lights",
        name="DomeLight",
    )
    randomize_dome_light(dome_light, dome_texture_urls, rng=rng)

    # Create a pallet with collision to drop boxes onto, its materials will be randomized.
    rep.functional.create.scope(name="Assets", parent="/SDG")
    rep.functional.create.scope(name="Materials", parent="/SDG")
    pallet_url = assets_root_path + "/Isaac/Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd"
    pallet = rep.functional.create.reference(
        usd_path=pallet_url,
        parent="/SDG/Assets",
        name="Pallet",
        semantics={"class": "pallet"},
    )
    # 重要内容：托盘设为运动学刚体（kinematicEnabled=True）——箱子撞上来时托盘不动，
    #   只让箱子堆叠；with_collider=True 同时给它加碰撞体。
    rep.functional.physics.apply_rigid_body(pallet, with_collider=True, kinematicEnabled=True)
    pallet_materials = []
    for i in range(5):
        color = rng.generator.uniform((0.45, 0.3, 0.15), (0.95, 0.85, 0.55), size=3)
        pallet_materials.append(
            rep.functional.create.material(
                mdl="OmniPBR.mdl",
                diffuse_color_constant=tuple(float(channel) for channel in color),
                reflection_roughness_constant=float(rng.generator.uniform(0.45, 0.95)),
                metallic_constant=float(rng.generator.uniform(0.0, 0.05)),
                name=f"PalletMaterial_{i}",
                parent="/SDG/Materials",
            )
        )
    randomize_pallet(pallet, pallet_materials, rng=rng)

    # Create primitive distractors to randomly place around the scene.
    rep.functional.create.scope(name="Distractors", parent="/SDG/Assets")
    cube_distractors = rep.functional.create_batch.cube(
        count=NUM_PRIM_DISTRACTORS,
        parent="/SDG/Assets/Distractors",
        name="DistractorCube",
        semantics={"class": "distractor"},
    )
    sphere_distractors = rep.functional.create_batch.sphere(
        count=NUM_PRIM_DISTRACTORS,
        parent="/SDG/Assets/Distractors",
        name="DistractorSphere",
        semantics={"class": "distractor"},
    )
    cylinder_distractors = rep.functional.create_batch.cylinder(
        count=NUM_PRIM_DISTRACTORS,
        parent="/SDG/Assets/Distractors",
        name="DistractorCylinder",
        semantics={"class": "distractor"},
    )
    cone_distractors = rep.functional.create_batch.cone(
        count=NUM_PRIM_DISTRACTORS,
        parent="/SDG/Assets/Distractors",
        name="DistractorCone",
        semantics={"class": "distractor"},
    )
    distractors = cube_distractors + sphere_distractors + cylinder_distractors + cone_distractors
    randomize_distractors(distractors, rng=rng)

    # Create boxes with rigid body dynamics to randomly drop onto the pallet.
    cardbox_url = assets_root_path + "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxD_04.usd"
    boxes = []
    for i in range(NUM_DROP_BOXES):
        box = rep.functional.create.reference(
            usd_path=cardbox_url,
            parent="/SDG/Assets",
            name=f"Box_{i}",
            semantics={"class": "cardbox"},
        )
        # The referenced box has mesh children, so set a simple box collider on each mesh.
        # 重要内容：参考资产内部是多个 Mesh，逐个 Mesh 加 boundingCube 近似碰撞体
        #   （比三角网格快且稳），外层再 Apply 一次刚体。
        for child_prim in Usd.PrimRange(box):
            if child_prim.IsA(UsdGeom.Mesh):
                mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(child_prim)
                mesh_collision_api.CreateApproximationAttr().Set("boundingCube")
                rep.functional.physics.apply_rigid_body(child_prim, with_collider=True, approximation="boundingCube")
        rep.functional.physics.apply_rigid_body(box)
        boxes.append(box)
    randomize_boxes(boxes, start_height=0.3, rng=rng)

    # Drop the boxes.
    # 重要内容：可选"渲染掉落"或"纯物理掉落"。
    # [隐患] 4.5 中 SimulationManager.step() 只推进 PhysX、不会把位姿写回 USD
    #        （Kit 只在 timeline play 的更新循环里做 USD 回写），而渲染器只读 USD
    #        → 纯物理模式下截到的图是"箱体悬浮在初始抛掷位姿"。移植版在 stepping
    #        后用 get_rigidbody_transformation() 手动回写 xformOp:translate/orient。
    if physics_only:
        SimulationManager.step(steps=NUM_SIMULATION_FRAMES)
    else:
        timeline.play()
        for _ in range(NUM_SIMULATION_FRAMES):
            simulation_app.update()
        timeline.pause()

    # Setup SDG.
    rep.functional.create.scope(name="Cameras", parent="/SDG")
    cam = rep.functional.create.camera(
        position=(3.0, 3.0, 2.0), look_at=(0, 0, 0.4), parent="/SDG/Cameras", name="Camera"
    )
    rp = rep.create.render_product(cam, RESOLUTION, name="rp_workflow_01")
    # Disable render products by default and only enable them at capture time.
    rp.hydra_texture.set_updates_enabled(False)

    # Attach a `BasicWriter` to save the data
    # 重要内容：BasicWriter + DiskBackend 是 SDG 输出的标准组合：
    #   rgb=RGB 图，semantic_segmentation=语义图，colorize=彩色语义图（调色板着色）。
    #   输出目录按模式区分：_out_workflow_01_render / _out_workflow_01_physics。
    backend = rep.backends.get("DiskBackend")
    out_dir = os.path.join(os.getcwd(), f"_out_workflow_01_{'physics' if physics_only else 'render'}")
    backend.initialize(output_dir=out_dir)
    print(f"[SDG] Output directory: {out_dir}")
    writer = rep.writers.get("BasicWriter")
    writer.initialize(
        backend=backend,
        rgb=True,
        semantic_segmentation=True,
        colorize_semantic_segmentation=True,
    )
    writer.attach(rp)

    for i in range(num_captures):
        print(f"[SDG] Capture {i + 1}/{num_captures}")

        # Run the randomizers on the scene.
        # 每帧采集前重新随机：光照 / 干扰物 / 托盘材质（纯外观域随机化）
        randomize_dome_light(dome_light, dome_texture_urls, rng=rng)
        randomize_distractors(distractors, rng=rng)
        randomize_pallet(pallet, pallet_materials, rng=rng)

        # Re-drop one box so each capture has a slightly different physical arrangement.
        # 重要内容：每帧只重掉落 1 个随机箱子，形成"已落定堆 + 新落下 1 箱"的渐变态；
        #   起始高度 1.2m 比初始掉落更高，落定后的堆叠形态每帧都不同。
        box = boxes[int(rng.generator.integers(0, len(boxes)))]
        randomize_boxes([box], start_height=1.2, rng=rng)
        if physics_only:
            SimulationManager.step(steps=NUM_SIMULATION_FRAMES)
        else:
            timeline.play()
            for _ in range(NUM_SIMULATION_FRAMES):
                simulation_app.update()
            timeline.pause()

        # Sample a new camera position on a small orbit while looking at the pallet.
        randomize_camera(cam, pallet, rng=rng)

        # Enable rendering only for the capture step to avoid extra GPU work.
        rp.hydra_texture.set_updates_enabled(True)
        if physics_only:
            # Reset DLSS history after physics-only settling to avoid ghosting on capture
            # [隐患] 纯物理模式跳过了全部中间渲染帧，DLSS 历史缓冲停在旧内容上，
            #        直接截帧会有残影 → 必须先强制重置 DLSS 参数再截帧。
            carb.settings.get_settings().set("/rtx-transient/post/dlss/forceParamReset", True)
        # 重要内容：orchestrator.step 只截这一帧；rt_subframes=8 让渲染内部收敛；
        #   截帧前后开关 hydra_texture updates，避免平时浪费 GPU。
        rep.orchestrator.step(delta_time=0.0, rt_subframes=RT_SUBFRAMES)
        rp.hydra_texture.set_updates_enabled(False)

    # Cleanup.
    rep.orchestrator.wait_until_complete()
    writer.detach()
    rp.destroy()


def run_workflows(num_captures: int) -> None:
    """Run the rendered and physics-only workflow variants.

    Args:
        num_captures: Number of images to capture per workflow.
    """
    # 重要内容：先跑 render 模式，再跑 physics_only 模式，各自独立建场景/输出目录。
    # [隐患] 第二次 run_workflow 会重新 open_stage 换 stage；4.5 移植版中若把张量
    #        仿真视图缓存为模块全局变量，会在此时失效（陈旧 stage 引用），
    #        因此移植版每次传送刚体都新建一次仿真视图。
    print("[SDG] Running workflow and rendering physics simulation frames")
    run_workflow(physics_only=False, num_captures=num_captures)
    print("[SDG] Running workflow without rendering physics simulation frames")
    run_workflow(physics_only=True, num_captures=num_captures)


run_workflows(args.num_captures)
