"""Generate palletized box stacks across randomized scenes.

Each scene chooses an environment, scatters pallets, builds box stacks, and captures camera views.

说明：官方示例按 Isaac Sim 5.x 编写，本文件已移植到本机 Isaac Sim 4.5（Replicator 1.11）。
5.x 原版备份在 collision_checked_original_5x.py.bak；所有改动处均以 "[4.5 改动]" 标注：
  1. isaacsim.core.experimental.utils.bounds 在 4.5 不存在
     → 改用 isaacsim.core.utils.bounds；其 compute_aabb(bbox_cache, prim_path, include_children)
       参数顺序与返回格式（[minx,miny,minz,maxx,maxy,maxz]）与 5.x 实验版不同；
  2. omni.replicator.core.scripts.functional.utils 不存在 → 自写 get_world_position（USD 计算）；
  3. rep.functional.create / modify 在 Replicator 1.11 不存在
     → 场景搭建与姿态修改改用 pxr USD API（reference 用 add_reference_to_stage）；
  4. rep.functional.randomizer.scatter_2d 不存在
     → 自写 _place_rects 做 2D 拒绝采样 scatter，用轴对齐包围盒（AABB）做碰撞检查，
       替代原版的网格碰撞烘焙检查；失败重试次数用完后抛 ValueError，与原版行为对齐；
  5. 原版为 scatter_2d 创建的不可见采样面（plane）在 4.5 方案里不再需要，直接按区域尺寸采样；
  6. rep.rng.ReplicatorRNG 独立使用时内部 generator 恒为 None → 直接用 numpy 的 default_rng；
  7. rep.functional.physics.apply_collider 在 1.11 存在，调用保持不变；
  8. 相机 look_at 参数 → 手写朝向矩阵写入 xformOp:transform；
  9. render_product 的相机参数改为 prim 路径字符串，其余（BasicWriter + DiskBackend、
     orchestrator.step、DLSS 设置）与官方一致。
"""

import math
import os
from typing import Any

import numpy as np

# 启动配置 - 必须先导入 SimulationApp 并实例化，之后才能导入 omni/isaacsim 模块
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True,
                                "width": 512,
                                "height": 512,
                                "extra_args": ["--/app/vulkan=false"]})  # 强制 D3D12 渲染后端，否则会走 Vulkan 并在启动阶段崩溃

import argparse

import carb
import carb.settings
import omni.replicator.core as rep
import omni.usd
# [4.5 改动] 原为 isaacsim.core.experimental.utils.bounds（5.x 才有）
import isaacsim.core.utils.bounds as bounds_utils
# [4.5 改动] 原版用 rep.functional.create.reference，这里改用 4.5 的 USD 引用工具
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Semantics, Usd, UsdGeom, UsdLux

# 全局参数
DEFAULT_ENV_URLS = [
    "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
    None,
]
PALLET_URL = "/Isaac/Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd"
BOX_URLS = [
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxC_01.usd",
    "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxD_01.usd",
]

TOTAL_CAPTURES = 5
CAPTURES_PER_SCENE = 3
RESOLUTION = (1280, 720)
RT_SUBFRAMES = 8
PALLET_COUNT_RANGE = range(2, 6)
STACK_COUNT_RANGE = range(1, 4)
BOXES_PER_STACK_RANGE = range(1, 6)
STACK_SCATTER_AREA_SCALE = 0.9
# [4.5 改动] 原版 scatter_2d 采样面的尺寸由 plane 的 scale(5,5) 决定，这里改为显式区域边长
PALLET_SCATTER_AREA_SIZE = (5.0, 5.0)
CAMERA_PATH = "/World/SDG/Camera"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--num-captures",
    type=int,
    default=TOTAL_CAPTURES,
    help="Total number of SDG captures to write across all scenes.",
)
args, _ = parser.parse_known_args()


def define_semantics(prim: Usd.Prim, semantic_class: str) -> None:
    """Tag a prim with a semantic class so it shows up in the segmentation maps."""
    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr().Set("class")
    sem.CreateSemanticDataAttr().Set(semantic_class)


def set_pose(
    prim: Usd.Prim,
    *,
    translate: tuple | None = None,
    rotate_xyz: tuple | None = None,
    scale: float | tuple | None = None,
) -> None:
    """Author the prim's pose through translate/orient/scale xform ops."""
    xformable = UsdGeom.Xformable(prim)
    ops = {op.GetOpName(): op for op in xformable.GetOrderedXformOps()}
    if translate is not None:
        translate_op = ops.get("xformOp:translate") or xformable.AddTranslateOp()
        translate_op.Set(Gf.Vec3d(*translate))
    if rotate_xyz is not None:
        orient_op = ops.get("xformOp:orient") or xformable.AddOrientOp()
        rx, ry, rz = rotate_xyz
        rotation = (
            Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), rz)
            * Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), ry)
            * Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), rx)
        )
        quat = rotation.GetQuat()
        orient_op.Set(Gf.Quatf(quat.GetReal(), Gf.Vec3f(*quat.GetImaginary())))
    if scale is not None:
        scale_vec = (scale, scale, scale) if isinstance(scale, float) else scale
        scale_op = ops.get("xformOp:scale") or xformable.AddScaleOp()
        scale_op.Set(Gf.Vec3f(*scale_vec))


def get_world_position(prim: Usd.Prim) -> Gf.Vec3d:
    """Return the prim's world-space translation.

    [4.5 改动] 原版用 rep_utils.get_world_position（omni.replicator.core.scripts.functional.utils，
    5.x 才有）；场景层级均为单位变换，直接用 USD 计算世界变换。
    """
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()


def compute_prim_aabb(prim: Usd.Prim, bbox_cache: UsdGeom.BBoxCache) -> np.ndarray:
    """Compute an AABB including children.

    [4.5 改动] 原版 bounds_utils.compute_aabb(pallet, bbox_cache=..., include_children=True)；
    4.5 的工具函数签名是 compute_aabb(bbox_cache, prim_path, include_children)，按路径计算。
    """
    return bounds_utils.compute_aabb(bbox_cache, str(prim.GetPath()), include_children=True)


def _rects_overlap(a: tuple, b: tuple, padding: float) -> bool:
    return not (
        a[2] + padding <= b[0] or b[2] + padding <= a[0] or a[3] + padding <= b[1] or b[3] + padding <= a[1]
    )


def _place_rects(
    rng: Any,
    footprints: list[tuple],
    center_xy: tuple,
    area_wh: tuple,
    max_attempts: int = 200,
) -> list[tuple]:
    """Sample non-overlapping 2D positions inside an area.

    [4.5 改动] 原版用 rep.functional.randomizer.scatter_2d(check_for_collisions=True)；
    这里用拒绝采样 + 轴对齐包围盒碰撞检查替代，找不到位置时抛 ValueError（与原版一致的失败语义）。
    """
    placed_rects: list[tuple] = []
    points: list[tuple] = []
    cx, cy = center_xy
    for fw, fh in footprints:
        lim_x = max(area_wh[0] * 0.5 - fw * 0.5, 0.0)
        lim_y = max(area_wh[1] * 0.5 - fh * 0.5, 0.0)
        for _ in range(max_attempts):
            x = cx + float(rng.uniform(-lim_x, lim_x))
            y = cy + float(rng.uniform(-lim_y, lim_y))
            rect = (x - fw * 0.5, y - fh * 0.5, x + fw * 0.5, y + fh * 0.5)
            if all(not _rects_overlap(rect, other, 0.02) for other in placed_rects):
                placed_rects.append(rect)
                points.append((x, y))
                break
        else:
            raise ValueError("could not place all items without overlap")
    return points


def create_pallets_on_floor(scene_scope_path: str, assets_root_path: str, rng: Any) -> list[Usd.Prim]:
    """Create and scatter pallets on the floor.

    Args:
        scene_scope_path: Parent scope under which to create scene prims.
        assets_root_path: Root URL prepended to the pallet asset path.
        rng: numpy random generator that samples pallet count and placement.

    Returns:
        Pallet prims scattered across the floor.
    """
    pallet_count = int(rng.integers(PALLET_COUNT_RANGE.start, PALLET_COUNT_RANGE.stop))
    pallets = []
    for i in range(pallet_count):
        # [4.5 改动] rep.functional.create.reference → add_reference_to_stage + set_pose；
        # 原版 semantics={"class": "pallet"} 参数 → define_semantics（根 prim 与子 Mesh 都打标）
        pallet_prim = add_reference_to_stage(
            usd_path=assets_root_path + PALLET_URL,
            prim_path=f"{scene_scope_path}/Pallet_{i}",
        )
        set_pose(
            pallet_prim,
            translate=(i * 2.0, 0.0, 0.0),
            rotate_xyz=(0.0, 0.0, float(rng.choice([0.0, 90.0, 180.0, 270.0]))),
        )
        define_semantics(pallet_prim, "pallet")
        for child_prim in Usd.PrimRange(pallet_prim):
            if child_prim.IsA(UsdGeom.Mesh):
                define_semantics(child_prim, "pallet")
        pallets.append(pallet_prim)

    simulation_app.update()
    # [4.5 改动] scatter_2d 换成 _place_rects；先用包围盒算出每个托盘的落地高度与占地尺寸
    bbox_cache = bounds_utils.create_bbox_cache()
    footprints = []
    floor_offsets = []
    for pallet in pallets:
        aabb = compute_prim_aabb(pallet, bbox_cache)
        footprints.append((float(aabb[3] - aabb[0]), float(aabb[4] - aabb[1])))
        floor_offsets.append(float(-aabb[2]))
    positions = _place_rects(rng, footprints, (0.0, 0.0), PALLET_SCATTER_AREA_SIZE)
    for pallet, (x, y), floor_offset in zip(pallets, positions, floor_offsets):
        # 让测量出的底面正好落在 z=0 地面上（原版是 modify.pose + write_to_usd）
        set_pose(pallet, translate=(x, y, floor_offset))
    simulation_app.update()
    return pallets


def create_stacks_on_pallet(
    scene_scope_path: str, pallet_index: int, pallet: Usd.Prim, assets_root_path: str, rng: Any
) -> list[Usd.Prim]:
    """Create randomized box stacks on a pallet.

    Args:
        scene_scope_path: Parent scope under which to create box prims.
        pallet_index: Index used to generate unique prim names for this pallet.
        pallet: Pallet prim whose bounds define the stack area.
        assets_root_path: Root URL prepended to each box asset path.
        rng: numpy random generator that samples stack counts, assets, and placement.

    Returns:
        Box prims arranged into stacks on the pallet.

    Raises:
        ValueError: If no stack can be scattered on the pallet.
    """
    stage = omni.usd.get_context().get_stage()
    bbox_cache = bounds_utils.create_bbox_cache()
    pallet_bounds = compute_prim_aabb(pallet, bbox_cache)
    pallet_origin = get_world_position(pallet)
    stack_count = int(rng.integers(STACK_COUNT_RANGE.start, STACK_COUNT_RANGE.stop))
    pallet_top_z = float(pallet_bounds[5])
    pallet_center_x = float(pallet_origin[0])
    pallet_center_y = float(pallet_origin[1])
    pallet_size_x = float(pallet_bounds[3] - pallet_bounds[0])
    pallet_size_y = float(pallet_bounds[4] - pallet_bounds[1])

    base_boxes = []
    stack_data = []
    for i in range(stack_count):
        box_url = BOX_URLS[int(rng.integers(0, len(BOX_URLS)))]
        box_prim = add_reference_to_stage(
            usd_path=assets_root_path + box_url,
            prim_path=f"{scene_scope_path}/Pallet_{pallet_index}_BoxStack_{i}_Base",
        )
        set_pose(box_prim, translate=(i * 2.0, 0.0, pallet_top_z + 1.0))
        define_semantics(box_prim, "cardbox")
        for child_prim in Usd.PrimRange(box_prim):
            if child_prim.IsA(UsdGeom.Mesh):
                define_semantics(child_prim, "cardbox")
        base_boxes.append(box_prim)
        stack_data.append(
            {
                "box": box_prim,
                "url": assets_root_path + box_url,
                "height_count": int(rng.integers(BOXES_PER_STACK_RANGE.start, BOXES_PER_STACK_RANGE.stop)),
            }
        )

    simulation_app.update()
    bbox_cache = bounds_utils.create_bbox_cache()
    max_box_height = 0.0
    for stack in stack_data:
        aabb = compute_prim_aabb(stack["box"], bbox_cache)
        origin = get_world_position(stack["box"])
        stack["size"] = (
            float(aabb[3] - aabb[0]),
            float(aabb[4] - aabb[1]),
            float(aabb[5] - aabb[2]),
        )
        # Referenced box assets use an origin near the bottom, so keep this offset when stacking.
        stack["origin_to_bottom"] = float(origin[2] - aabb[2])
        max_box_height = max(max_box_height, stack["size"][2])

    # [4.5 改动] 原版在托盘顶面创建一个 0.9 倍尺寸的不可见 plane 再 scatter_2d；
    # 这里直接以托盘中心为原点、按区域尺寸做拒绝采样，不再创建采样面
    while True:
        try:
            stack_positions = _place_rects(
                rng,
                [(stack["size"][0], stack["size"][1]) for stack in stack_data],
                (pallet_center_x, pallet_center_y),
                (pallet_size_x * STACK_SCATTER_AREA_SCALE, pallet_size_y * STACK_SCATTER_AREA_SCALE),
            )
            break
        except ValueError:
            if len(base_boxes) <= 1:
                raise
            stack_data.pop()
            removed_box = base_boxes.pop()
            stage.RemovePrim(removed_box.GetPath())
            print(
                f"[SDG] Warning: could not scatter {len(base_boxes) + 1} stacks on pallet {pallet_index}; "
                f"retrying with {len(base_boxes)}."
            )
            simulation_app.update()

    all_boxes = list(base_boxes)
    for stack_idx, stack in enumerate(stack_data):
        _, _, box_height = stack["size"]
        origin_to_bottom = stack["origin_to_bottom"]
        origin_x = float(stack_positions[stack_idx][0])
        origin_y = float(stack_positions[stack_idx][1])

        # Referenced box assets use an origin near the bottom, so keep this offset when stacking.
        set_pose(stack["box"], translate=(origin_x, origin_y, pallet_top_z + origin_to_bottom))

        for level in range(1, stack["height_count"]):
            level_prim = add_reference_to_stage(
                usd_path=stack["url"],
                prim_path=f"{scene_scope_path}/Pallet_{pallet_index}_BoxStack_{stack_idx}_{level}",
            )
            set_pose(
                level_prim,
                translate=(origin_x, origin_y, pallet_top_z + origin_to_bottom + box_height * level),
            )
            define_semantics(level_prim, "cardbox")
            for child_prim in Usd.PrimRange(level_prim):
                if child_prim.IsA(UsdGeom.Mesh):
                    define_semantics(child_prim, "cardbox")
            all_boxes.append(level_prim)

    return all_boxes


def randomize_camera(camera: Usd.Prim, pallet: Usd.Prim, rng: Any) -> None:
    """Randomize a camera pose around the selected pallet.

    Args:
        camera: Camera prim to position and orient.
        pallet: Pallet prim whose bounds define the camera target.
        rng: numpy random generator that samples the orbit position.
        
        功能：相机朝向没有现成 look-at 参数，代码自己算 4×4 矩阵，然后 AddTransformOp()（或找到已有的 xformOp:transform）直接 Set 一个矩阵。
    """
    bbox_cache = bounds_utils.create_bbox_cache()
    pallet_bounds = compute_prim_aabb(pallet, bbox_cache)
    pallet_origin = get_world_position(pallet)
    target = (
        float(pallet_origin[0]),
        float(pallet_origin[1]),
        float(pallet_bounds[5] + 0.5),
    )
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    radius = float(rng.uniform(2.4, 3.2))
    height = float(rng.uniform(1.4, 2.2))
    # [4.5 改动] 原版 modify.pose(look_at=...) → 手写相机朝向矩阵；Usd 相机沿本地 -Z 观察，
    # Gf 行向量约定下前三行为本地轴世界方向、第四行为位置
    eye = Gf.Vec3d(
        target[0] + radius * math.cos(theta),
        target[1] + radius * math.sin(theta),
        target[2] + height,
    )
    look_at = Gf.Vec3d(*target)
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    forward = (look_at - eye).GetNormalized()
    right = Gf.Cross(forward, up).GetNormalized()
    up_corrected = Gf.Cross(right, forward)
    matrix = Gf.Matrix4d()
    matrix.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0.0))
    matrix.SetRow(1, Gf.Vec4d(up_corrected[0], up_corrected[1], up_corrected[2], 0.0))
    matrix.SetRow(2, Gf.Vec4d(-forward[0], -forward[1], -forward[2], 0.0))
    matrix.SetRow(3, Gf.Vec4d(eye[0], eye[1], eye[2], 1.0))
    xformable = UsdGeom.Xformable(camera)
    transform_op = next((op for op in xformable.GetOrderedXformOps() if op.GetOpName() == "xformOp:transform"), None)
    if transform_op is None:
        transform_op = xformable.AddTransformOp()
    transform_op.Set(matrix)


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
    # [4.5 改动] 原版依赖 SimulationApp 的默认空 stage；这里显式新建，保证多次运行互不污染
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
    # [4.5 改动] rep.rng.ReplicatorRNG 独立使用时内部 generator 不初始化（恒为 None），直接用 numpy
    rng = np.random.default_rng(seed=42)

    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/SDG")

    # [4.5 改动] rep.functional.create.dome_light → UsdLux.DomeLight
    dome_light = UsdLux.DomeLight.Define(stage, "/World/SDG/DomeLight")
    dome_light.CreateIntensityAttr(500.0)

    # Use one camera and move it to each pallet before capturing.
    # [4.5 改动] rep.functional.create.camera → UsdGeom.Camera（朝向由 randomize_camera 写入）
    camera_prim = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    camera_prim.CreateFocalLengthAttr(24.0)
    camera_prim.CreateHorizontalApertureAttr(20.955)
    camera_prim.CreateVerticalApertureAttr(20.955 * RESOLUTION[1] / RESOLUTION[0])
    camera_prim.CreateClippingRangeAttr(Gf.Vec2f(1.0, 1000000.0))
    rp = rep.create.render_product(str(camera_prim.GetPath()), RESOLUTION, name="rp_workflow_02")
    rp.hydra_texture.set_updates_enabled(False)

    # Attach a `BasicWriter` to save RGB and colorized semantic labels.
    backend = rep.backends.get("DiskBackend")
    # 输出固定写到脚本所在目录，不随启动终端的工作目录漂移
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_out_workflow_02")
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

        # Use a unique scene scope per randomization so generated content stays fresh.
        scene_scope_name = f"Scene_{randomization_count}"
        scene_scope_path = f"/World/SDG/{scene_scope_name}"

        if stage.GetPrimAtPath(environment_scope_path).IsValid():
            stage.RemovePrim(environment_scope_path)
        if prev_scene_scope_path is not None and stage.GetPrimAtPath(prev_scene_scope_path).IsValid():
            stage.RemovePrim(prev_scene_scope_path)
        simulation_app.update()

        UsdGeom.Scope.Define(stage, environment_scope_path)
        # Pick an environment; None means use a generated ground plane.
        env_url = DEFAULT_ENV_URLS[int(rng.integers(0, len(DEFAULT_ENV_URLS)))]
        if env_url is None:
            # [4.5 改动] rep.functional.create.plane → 薄立方体地面（可见 + 顶面在 z=0），
            # 碰撞体用 boundingCube 近似；4.5 的 apply_collider 本身可直接沿用
            ground = UsdGeom.Cube.Define(stage, f"{environment_scope_path}/GroundPlane")
            ground.CreateSizeAttr(1.0)
            set_pose(ground.GetPrim(), translate=(0.0, 0.0, -0.05), scale=(100.0, 100.0, 0.1))
            rep.functional.physics.apply_collider(ground.GetPrim(), approximation="boundingCube")
        else:
            add_reference_to_stage(
                usd_path=assets_root_path + env_url,
                prim_path=f"{environment_scope_path}/Scene",
            )

        UsdGeom.Scope.Define(stage, scene_scope_path)
        prev_scene_scope_path = scene_scope_path

        # Choose the pallet count, scatter them, shuffle the order, then build stacks.
        pallets = create_pallets_on_floor(scene_scope_path, assets_root_path, rng)
        pallet_order = list(range(len(pallets)))
        rng.shuffle(pallet_order)
        pallets = [pallets[i] for i in pallet_order]
        for pallet_idx, pallet in enumerate(pallets):
            create_stacks_on_pallet(scene_scope_path, pallet_idx, pallet, assets_root_path, rng)

        captures_this_scene = min(CAPTURES_PER_SCENE, num_captures - capture_count)
        for capture_idx in range(captures_this_scene):
            pallet = pallets[capture_idx % len(pallets)]
            randomize_camera(camera_prim.GetPrim(), pallet, rng)

            capture_count += 1
            print(f"[SDG] Capture {capture_count}/{num_captures}")
            rp.hydra_texture.set_updates_enabled(True)
            rep.orchestrator.step(rt_subframes=RT_SUBFRAMES)
            rp.hydra_texture.set_updates_enabled(False)

    # Cleanup.
    rep.orchestrator.wait_until_complete()
    writer.detach()
    rp.destroy()


run_workflow(args.num_captures)
