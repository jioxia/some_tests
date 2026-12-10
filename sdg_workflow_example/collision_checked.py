"""Generate palletized box stacks across randomized scenes.

Each scene chooses an environment, scatters pallets, builds box stacks, and captures camera views.

=========================================================================
官方示例 collision_checked —— Isaac Sim 5.x 原版代码（学习参考，附注释）
=========================================================================
本文件 = SDG Workflow 官方教程 "collision_checked" 示例的 5.x 原版，保留原逻辑不动，
仅补充注释：参数说明、关键流程，以及在 Isaac Sim 4.5 上运行的隐患（以 [隐患] 标注）。

重要隐患（整体）：
  * 本文件按 5.x API 编写（Replicator functional 新接口、experimental 模块），
    在本机 Isaac Sim 4.5（Replicator 1.11）上直接运行会"静默失败"
    （无输出、进程退出码 0）。4.5 可运行的移植版见 git 提交 72f1038：
        git show 72f1038:sdg_workflow_example/collision_checked.py
  * 与 physics_settling 不同，本脚本【不做物理仿真】——托盘/纸箱全部靠几何计算
    直接摆到位（碰撞检查式散布），不存在 PhysX 回写/传送问题。

工作流概览（run_workflow）：
  循环构建随机场景（每场景最多 CAPTURES_PER_SCENE 帧）直到采满 num_captures 帧：
  1) 随机选环境：warehouse 仓库场景，或 None=程序化地面（带碰撞体）；
  2) 随机 2~5 个托盘，用隐藏采样面 + 碰撞检查散射到 5×5m 区域；
  3) 每个托盘上随机 1~3 摞、每摞 1~5 箱（同为碰撞检查式散射，放不下就减摞重试）；
  4) 每帧随机化相机视角（围绕托盘顶部小轨道），截帧输出到 _out_workflow_02/。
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
# [隐患] isaacsim.core.experimental.utils.bounds 是 5.x 实验模块，4.5 不存在；
#        4.5 对应 isaacsim.core.utils.bounds，且 compute_aabb 参数顺序不同
#        （bbox_cache 在前、按 prim 路径计算，返回 [minx,miny,minz,maxx,maxy,maxz]）。
import isaacsim.core.experimental.utils.bounds as bounds_utils
import omni.replicator.core as rep
import omni.usd
from isaacsim.storage.native import get_assets_root_path
# [隐患] functional.utils（get_world_position 所在模块）是 5.x 新路径，4.5 不存在；
#        移植版用 ComputeLocalToWorldTransform 自写世界坐标查询。
from omni.replicator.core.scripts.functional import utils as rep_utils

# ============================== 全局参数 ==============================
DEFAULT_ENV_URLS = [          # 环境二选一（随机抽取）：仓库场景 / None=程序化地面
    "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
    None,
]
PALLET_URL = "/Isaac/Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd"   # 托盘资产
BOX_URLS = [                  # 纸箱资产（两种规格，逐摞随机选）
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxC_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxD_01.usd",
]

TOTAL_CAPTURES = 5          # 总采集帧数（--num-captures 的默认值）
CAPTURES_PER_SCENE = 3      # 每个随机场景最多采几帧（5 帧 → 两个场景：3+2）
RESOLUTION = (1280, 720)    # 渲染分辨率
RT_SUBFRAMES = 8            # 每张截图渲染的收敛子帧数；太低会有 ghosting（残影）等伪影
PALLET_COUNT_RANGE = range(2, 6)      # 每场景随机托盘数：2~5 个
STACK_COUNT_RANGE = range(1, 4)       # 每托盘随机摞数：1~3 摞
BOXES_PER_STACK_RANGE = range(1, 6)   # 每摞随机箱数：1~5 箱
STACK_SCATTER_AREA_SCALE = 0.9         # 摞的散布区域 = 托盘顶面尺寸 × 0.9（四周留边）

parser = argparse.ArgumentParser()
parser.add_argument(
    "--num-captures",
    type=int,
    default=TOTAL_CAPTURES,
    help="Total number of SDG captures to write across all scenes.",
)
args, _ = parser.parse_known_args()


def create_pallets_on_floor(scene_scope_path: str, assets_root_path: str, rng: Any) -> list[Any]:
    """Create and scatter pallets on a hidden floor plane.

    Args:
        scene_scope_path: Parent scope under which to create scene prims.
        assets_root_path: Root URL prepended to the pallet asset path.
        rng: Replicator random generator that samples pallet count and placement.

    Returns:
        Pallet prims scattered across the floor plane.
    """
    # 重要内容：
    #   - 隐藏 plane 是 scatter_2d 的"采样面"：5×5m、不可见（visible=False），
    #     只参与碰撞检查散射，不会出现在渲染图里；
    #   - 托盘初始位置 (i*2, 0, 1) 只是临时排开，随后被 scatter_2d 重摆；
    #   - 托盘绕 Z 随机旋转 0/90/180/270°（保持与地面贴合）。
    # [隐患] rep.functional.create.plane/reference 与 randomizer.scatter_2d 都是
    #        5.x 接口；scatter_2d(check_for_collisions=True) 内部用网格碰撞烘焙
    #        判断重叠，4.5（Replicator 1.11）完全没有；移植版改为自写 2D AABB
    #        拒绝采样（失败抛 ValueError，与原版行为语义一致）。
    pallet_count = int(rng.generator.choice(PALLET_COUNT_RANGE))
    # Use a hidden floor plane as a sampling surface so scattered pallets avoid each other.
    floor_plane = rep.functional.create.plane(
        parent=scene_scope_path,
        name="PalletScatterPlane",
        position=(0.0, 0.0, 0.0),
        scale=(5.0, 5.0, 1.0),
        visible=False,
    )

    pallets = []
    for i in range(pallet_count):
        pallets.append(
            rep.functional.create.reference(
                usd_path=assets_root_path + PALLET_URL,
                parent=scene_scope_path,
                name=f"Pallet_{i}",
                position=(i * 2.0, 0.0, 1.0),
                rotation=(0.0, 0.0, float(rng.generator.choice([0.0, 90.0, 180.0, 270.0]))),
                semantics={"class": "pallet"},
            )
        )

    simulation_app.update()
    rep.functional.randomizer.scatter_2d(pallets, floor_plane, check_for_collisions=True, rng=rng)
    simulation_app.update()

    # 重要内容：用包围盒量出托盘底面高度，把原点抬高到"底面正好落在地面 z=0"。
    # [隐患] bounds_utils.compute_aabb(pallet, bbox_cache=...) 的调用风格是 5.x
    #        实验版签名；rep_utils.get_world_position 也来自 5.x 的 functional.utils。
    bbox_cache = bounds_utils.create_bbox_cache()
    for pallet in pallets:
        aabb = bounds_utils.compute_aabb(pallet, bbox_cache=bbox_cache, include_children=True)
        origin = rep_utils.get_world_position(pallet)
        origin_to_bottom = float(origin[2] - aabb[2])
        # Move the pallet origin so the measured bottom sits on the floor.
        rep.functional.modify.pose(
            pallet,
            position_value=(float(origin[0]), float(origin[1]), origin_to_bottom),
            write_to_usd=True,
        )

    simulation_app.update()
    return pallets


def create_stacks_on_pallet(
    scene_scope_path: str, pallet_index: int, pallet: Any, assets_root_path: str, rng: Any
) -> list[Any]:
    """Create randomized box stacks on a pallet.

    Args:
        scene_scope_path: Parent scope under which to create box prims.
        pallet_index: Index used to generate unique prim names for this pallet.
        pallet: Pallet prim whose bounds define the stack area.
        assets_root_path: Root URL prepended to each box asset path.
        rng: Replicator random generator that samples stack counts, assets, and placement.

    Returns:
        Box prims arranged into stacks on the pallet.

    Raises:
        ValueError: If Replicator cannot scatter even one stack on the pallet.
    """
    # 重要内容：
    #   - 摞高 = 单箱高度 × 随机箱数（height_count 即一摞的箱数）；
    #   - origin_to_bottom 是"原点到底面的偏移"——参考资产的轴心靠近箱底，
    #     堆叠时从托盘顶面 z 起逐层加上 box_height；
    #   - 采样用"托盘顶面 × 0.9"的隐藏 plane + offset（抬高半步，避免与托盘
    #     碰撞烘焙网格相交而被判为碰撞）；
    #   - 放不下时从栈数据里弹掉一摞、删 prim 后重试（Warning 会打印），
    #     最后一摞都放不下才抛 ValueError 向上传播。
    # [隐患] plane/scatter_2d/modify.pose/get_world_position/compute_aabb 均为
    #        5.x 接口，4.5 不存在（见文件头移植要点）。
    bbox_cache = bounds_utils.create_bbox_cache()
    pallet_bounds = bounds_utils.compute_aabb(pallet, bbox_cache=bbox_cache, include_children=True)
    pallet_origin = rep_utils.get_world_position(pallet)
    stack_count = int(rng.generator.choice(STACK_COUNT_RANGE))
    pallet_top_z = float(pallet_bounds[5])
    pallet_center_x = float(pallet_origin[0])
    pallet_center_y = float(pallet_origin[1])
    pallet_size_x = float(pallet_bounds[3] - pallet_bounds[0])
    pallet_size_y = float(pallet_bounds[4] - pallet_bounds[1])

    base_boxes = []
    stack_data = []
    for i in range(stack_count):
        box_url = BOX_URLS[int(rng.generator.integers(0, len(BOX_URLS)))]
        box = rep.functional.create.reference(
            usd_path=assets_root_path + box_url,
            parent=scene_scope_path,
            name=f"Pallet_{pallet_index}_BoxStack_{i}_Base",
            position=(i * 2.0, 0.0, pallet_top_z + 1.0),
            semantics={"class": "cardbox"},
        )
        base_boxes.append(box)
        stack_data.append(
            {
                "box": box,
                "url": assets_root_path + box_url,
                "height_count": int(rng.generator.choice(BOXES_PER_STACK_RANGE)),
            }
        )

    simulation_app.update()
    bbox_cache = bounds_utils.create_bbox_cache()
    max_box_height = 0.0
    for stack in stack_data:
        aabb = bounds_utils.compute_aabb(stack["box"], bbox_cache=bbox_cache, include_children=True)
        origin = rep_utils.get_world_position(stack["box"])
        stack["size"] = (
            float(aabb[3] - aabb[0]),
            float(aabb[4] - aabb[1]),
            float(aabb[5] - aabb[2]),
        )
        # Referenced box assets use an origin near the bottom, so keep this offset when stacking.
        stack["origin_to_bottom"] = float(origin[2] - aabb[2])
        max_box_height = max(max_box_height, stack["size"][2])

    # Scatter stack bases on a hidden plane smaller than the pallet top.
    scatter_plane = rep.functional.create.plane(
        parent=scene_scope_path,
        name=f"Pallet_{pallet_index}_StackScatterPlane",
        position=(pallet_center_x, pallet_center_y, pallet_top_z),
        scale=(pallet_size_x * STACK_SCATTER_AREA_SCALE, pallet_size_y * STACK_SCATTER_AREA_SCALE, 1.0),
        visible=False,
    )

    # 重要内容：碰撞检查式重试循环——scatter_2d 放不下时抛 ValueError，
    #   这里捕获后"减一摞再试"，直到能放下或只剩一摞（再失败就让异常抛出）。
    while True:
        try:
            rep.functional.randomizer.scatter_2d(
                base_boxes,
                scatter_plane,
                offset=max_box_height * 0.5,
                check_for_collisions=True,
                rng=rng,
            )
            break
        except ValueError:
            if len(base_boxes) <= 1:
                raise
            stack_data.pop()
            removed_box = base_boxes.pop()
            omni.usd.get_context().get_stage().RemovePrim(removed_box.GetPath())
            print(
                f"[SDG] Warning: could not scatter {len(base_boxes) + 1} stacks on pallet {pallet_index}; "
                f"retrying with {len(base_boxes)}."
            )
            simulation_app.update()
    simulation_app.update()

    # 重要内容：层叠时上层箱子直接按 box_height 逐层叠加（几何摆位，非物理堆叠）。
    all_boxes = list(base_boxes)
    for stack_idx, stack in enumerate(stack_data):
        _, _, box_height = stack["size"]
        origin_to_bottom = stack["origin_to_bottom"]
        origin = rep_utils.get_world_position(stack["box"])
        origin_x = float(origin[0])
        origin_y = float(origin[1])

        rep.functional.modify.pose(
            stack["box"],
            position_value=(origin_x, origin_y, pallet_top_z + origin_to_bottom),
            write_to_usd=True,
        )

        for level in range(1, stack["height_count"]):
            all_boxes.append(
                rep.functional.create.reference(
                    usd_path=stack["url"],
                    parent=scene_scope_path,
                    name=f"Pallet_{pallet_index}_BoxStack_{stack_idx}_{level}",
                    position=(origin_x, origin_y, pallet_top_z + origin_to_bottom + box_height * level),
                    semantics={"class": "cardbox"},
                )
            )

    return all_boxes


def randomize_camera(camera: Any, pallet: Any, rng: Any) -> None:
    """Randomize a camera pose around the selected pallet.

    Args:
        camera: Camera prim to position and orient.
        pallet: Pallet prim whose bounds define the camera target.
        rng: Replicator random generator that samples the orbit position.
    """
    # 重要内容：目标点 = 托盘位置 + 包围盒顶 + 0.5m；相机在 2.4~3.2m 轨道上
    #   随机方位角、高出目标 1.4~2.2m，始终 look_at 目标。
    # [隐患] modify.pose(look_at=...) 是 5.x 接口；移植版用朝向矩阵写
    #        xformOp:transform（Usd 相机沿本地 -Z 观察）。
    bbox_cache = bounds_utils.create_bbox_cache()
    pallet_bounds = bounds_utils.compute_aabb(pallet, bbox_cache=bbox_cache, include_children=True)
    pallet_origin = rep_utils.get_world_position(pallet)
    target = (
        float(pallet_origin[0]),
        float(pallet_origin[1]),
        float(pallet_bounds[5] + 0.5),
    )
    theta = float(rng.generator.uniform(0.0, 2.0 * math.pi))
    radius = float(rng.generator.uniform(2.4, 3.2))
    height = float(rng.generator.uniform(1.4, 2.2))
    rep.functional.modify.pose(
        camera,
        position_value=(
            target[0] + radius * math.cos(theta),
            target[1] + radius * math.sin(theta),
            target[2] + height,
        ),
        look_at_value=target,
        look_at_up_axis=(0, 0, 1),
        write_to_usd=True,
    )


def run_workflow(num_captures: int) -> None:
    """Run the multi-scene pallet stack SDG workflow.

    Args:
        num_captures: Total number of randomized pallet-stack images to capture.
    """
    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        carb.log_error("[SDG] Could not resolve assets root path; aborting.")
        return

    # Create a clean stage for this tutorial workflow.
    # 建全新空 stage，保证单次运行内场景从零开始。
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        carb.log_error("[SDG] Could not create a new stage; aborting.")
        return

    # Disable automatic capture so only explicit `step()` calls write frames.
    rep.orchestrator.set_capture_on_play(False)

    # Set DLSS to Quality mode to reduce low-resolution SDG rendering artifacts.
    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)

    # Seed the randomizer so re-running the script produces the same scene.
    # [隐患] 4.5 中 ReplicatorRNG 独立使用时内部 generator 恒为 None →
    #        所有 rng.generator.xxx 取样调用会崩；
    #        移植版改用 numpy.random.default_rng(seed=42)。
    rng = rep.rng.ReplicatorRNG(seed=42)

    # [隐患] rep.functional.create.*（xform/scope/dome_light/camera/reference/plane）
    #        在 4.5 不存在；移植版改用 pxr：UsdGeom.Xform/Scope/Camera、
    #        UsdLux.DomeLight、add_reference_to_stage。
    rep.functional.create.xform(name="World")
    rep.functional.create.xform(parent="/World", name="SDG")

    # Keep generated SDG content separate from the randomized environment.
    rep.functional.create.dome_light(intensity=500, parent="/World/SDG", name="DomeLight")

    # Use one camera and move it to each pallet before capturing.
    cam = rep.functional.create.camera(position=(3, 3, 3), look_at=(0, 0, 0), parent="/World/SDG", name="Camera")
    rp = rep.create.render_product(cam, RESOLUTION, name="rp_workflow_02")
    rp.hydra_texture.set_updates_enabled(False)

    # Attach a `BasicWriter` to save RGB and colorized semantic labels.
    # 重要内容：rgb=True + semantic_segmentation=True + colorize=True——
    #   同时产出原图、语义索引图与彩色语义图；输出到 _out_workflow_02/。
    backend = rep.backends.get("DiskBackend")
    out_dir = os.path.join(os.getcwd(), "_out_workflow_02")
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

    environment_scope_path = "/World/Environment"
    capture_count = 0
    randomization_count = 0
    prev_scene_scope_path = None

    while capture_count < num_captures:
        randomization_count += 1
        print(f"[SDG] Randomization {randomization_count}")

        # Use a unique scene scope per randomization so Replicator's scatter mesh cache stays fresh.
        # 重要内容：每次随机化都换新的 scene scope——旧场景整体删除后，
        #   Replicator 散射用的 mesh 缓存仍可能指向旧网格，换 scope 可强制刷新。
        scene_scope_name = f"Scene_{randomization_count}"
        scene_scope_path = f"/World/SDG/{scene_scope_name}"

        if stage.GetPrimAtPath(environment_scope_path).IsValid():
            stage.RemovePrim(environment_scope_path)
        if prev_scene_scope_path is not None and stage.GetPrimAtPath(prev_scene_scope_path).IsValid():
            stage.RemovePrim(prev_scene_scope_path)
        simulation_app.update()

        rep.functional.create.scope(name="Environment", parent="/World")
        # Pick an environment; None means use a generated ground plane.
        env_url = DEFAULT_ENV_URLS[int(rng.generator.integers(0, len(DEFAULT_ENV_URLS)))]
        if env_url is None:
            # 程序化地面：100×100 的 plane + 碰撞体
            # [隐患] create.plane/apply_collider 为 5.x 接口；移植版用 100×100×0.1
            #        薄立方体 + approximation="boundingCube"。
            ground = rep.functional.create.plane(
                parent=environment_scope_path,
                name="GroundPlane",
                scale=(100, 100, 1),
            )
            rep.functional.physics.apply_collider(ground)
        else:
            rep.functional.create.reference(
                usd_path=assets_root_path + env_url,
                parent=environment_scope_path,
                name="Scene",
            )

        rep.functional.create.scope(name=scene_scope_name, parent="/World/SDG")
        prev_scene_scope_path = scene_scope_path

        # Choose the pallet count, scatter them, shuffle the order, then build stacks.
        # 重要内容：先 shuffle 托盘顺序再逐托盘堆箱，让每个托盘获得堆叠的机会更均匀。
        pallets = create_pallets_on_floor(scene_scope_path, assets_root_path, rng)
        pallet_order = list(range(len(pallets)))
        rng.generator.shuffle(pallet_order)
        pallets = [pallets[i] for i in pallet_order]
        for pallet_idx, pallet in enumerate(pallets):
            create_stacks_on_pallet(scene_scope_path, pallet_idx, pallet, assets_root_path, rng)

        captures_this_scene = min(CAPTURES_PER_SCENE, num_captures - capture_count)
        for capture_idx in range(captures_this_scene):
            # 重要内容：相机轮流对准不同托盘（capture_idx % 托盘数），
            #   并在截帧前重新随机化轨道视角。
            pallet = pallets[capture_idx % len(pallets)]
            randomize_camera(cam, pallet, rng)

            capture_count += 1
            print(f"[SDG] Capture {capture_count}/{num_captures}")
            rp.hydra_texture.set_updates_enabled(True)
            # 重要内容：orchestrator.step 只截这一帧；rt_subframes=8 让渲染内部收敛，
            #   前后开关 hydra_texture updates 避免平时浪费 GPU。
            rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)
            rp.hydra_texture.set_updates_enabled(False)

    # Cleanup.
    rep.orchestrator.wait_until_complete()
    writer.detach()
    rp.destroy()


run_workflow(args.num_captures)
