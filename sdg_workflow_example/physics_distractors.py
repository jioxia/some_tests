"""physics_settling 的变体项目：让干扰物也参与物理。

Basic SDG workflow with scene creation, asset placement, randomization, and data capture.

Boxes are randomized and simulated with physics before each capture.

与 physics_settling.py（官方示例的 4.5 移植版）的差异：
  1. 干扰物（cube/sphere/cylinder/cone）创建后立即 apply_collider + apply_rigid_body，
     从"悬浮的纯视觉道具"变成真正的动态刚体；
  2. randomize_distractors 改为"高空投放"：每个干扰物在托盘外围环带上方 1~2m 处
     随机姿态出生，随后下落、翻滚、与地面/托盘/箱子碰撞；
  3. 每次采集前把全部干扰物重新投放回空中，并用 tensor API 直接传送进 PhysX；
  4. 新增一块不可见的碰撞地面（Grid 环境的可见网格不带碰撞体，否则干扰物会掉出世界）；
  5. 输出目录改为 _out_distractors_{render,physics}，render product 改名，避免与
     physics_settling 的采集结果混淆。

实验性提示：
  - 干扰物是 10~20cm 的小刚体，比原脚本多 20 个动态体，物理开销明显增加；
    沉降帧数仍为 75，若干扰物很晚才落地可自行调大；
  - 干扰物从空中落下可能砸中箱堆，每次采集的堆叠结果比原脚本更"乱"，这是本实验的目的；
  - 已知问题（未解决）：完整流程里采集前重投放干扰物时，tensor API 按路径查找刚体失败
    （omni.physx.tensors 报 "Failed to find rigid body"，抛 AttributeError）；当时 PhysX actor
    实际存在（get_rigidbody_transformation 可查到，首轮落地沉降正常），且同样搭法在最小复刻
    场景里能被匹配，而 Xform 根上的箱子始终能匹配 → 触发条件尚未定位；
  - 下方保留原脚本的 4.5 移植说明（同样适用于本文件）。

说明：官方教程代码按 Isaac Sim 5.x 编写，本文件已移植到本机的 Isaac Sim 4.5（Replicator 1.11）。
原版运行即报 AttributeError（被 Kit 记入内部日志、进程仍返回 0，看起来"没有输出"），原因：
  1. rep.functional.create / modify / randomizer / create_batch 在 Replicator 1.11 中不存在
     （4.5 的 rep.functional 只有 physics 子模块）→ 场景搭建与随机化改为直接用 pxr USD API；
  2. SimulationManager.initialize_physics() / step() 在 4.5 的 SimulationManager 中不存在
     → 免渲染物理步进改用 rep.functional.physics.simulate()；
  3. apply_rigid_body(approximation=...) 的该参数在 4.5 中不被接受
     → 碰撞体单独用 apply_collider(approximation="boundingCube") 指定；
  4. apply_rigid_body 必须显式传 physics_scene（否则 1.11 会把 [None] 传给 SetTargets 报错）；
  5. rep.rng.ReplicatorRNG 独立使用时内部 generator 恒为 None → 直接用 numpy 的 default_rng；
  6. 物理沉降后 PhysX 会改写刚体的 xform 栈（translate/orient/scale），缓存的 xformOp 句柄会失效
     → 每次按 prim 路径重新获取，并统一用 xformOp:translate/orient 授权姿态；
  7. 结果写回链路和 5.x 不同：
     - 4.5 默认启用 fabric 时渲染读 fabric，USD/fabric/PhysX 三方状态容易不一致 → 先关 fabric，
       让 USD 成为唯一真源（/physics/updateToUsd=True）；
     - 关闭 fabric 后，正常 Kit 步进（timeline.play + update 循环）会把物理结果写回 USD；
     - 但 physics-only 用的 rep.functional.physics.simulate() 直接调 IPhysx 接口，不经 Kit 写回，
       结果只存在于 PhysX 内部 → 步进后手动把刚体位姿写回 USD（writeback_physx_poses）；
     - 暂停状态下通过 USD 修改刚体姿态不会同步进 PhysX（传送无效）→ 重投放改用
       tensor API（RigidBodyView.set_transforms）直接传送 PhysX 刚体。
其余流程（BasicWriter + DiskBackend、orchestrator.step、DLSS 设置）与官方一致。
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
import omni.physx
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.storage.native import get_assets_root_path
from omni.physics.tensors import create_simulation_view
from pxr import Gf, Sdf, Semantics, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

# 全局参数
NUM_CAPTURES = 5            # 默认采集帧数；每次采集生成一张 RGB + 语义分割图
RESOLUTION = (1280, 720)    # 渲染分辨率； SDG 常用 720 p，平衡速度与质量
RT_SUBFRAMES = 8            # 光线追踪子帧数；太低会导致 ghosting 等低质量伪影
NUM_DROP_BOXES = 10         # 每个场景中要掉落的箱子数量
NUM_SIMULATION_FRAMES = 75  # 每次掉落模拟的物理帧数；太少箱子没落稳，太多浪费算力
NUM_PRIM_DISTRACTORS = 5    # 每种干扰物的数量
ENV_URL = "/Isaac/Environments/Grid/default_environment.usd"
DOME_LIGHT_PATH = "/SDG/Lights/DomeLight"
CAMERA_PATH = "/SDG/Cameras/Camera"
GROUND_COLLIDER_PATH = "/SDG/Assets/GroundCollider"  # 不可见碰撞地面
DISTRACTOR_RING_RADIUS = (1.1, 1.8)  # 投放环带半径；托盘半对角线约 0.75m，取 1.1 起步避免直接砸托盘
DISTRACTOR_DROP_HEIGHT = (1.0, 2.0)  # 干扰物出生高度（离地，米）

parser = argparse.ArgumentParser()
parser.add_argument("--num-captures", type=int, default=NUM_CAPTURES, help="Number of SDG captures per workflow run.")  # --num-captures 命令行覆盖采集次数，方便快速试跑
args, _ = parser.parse_known_args()


def define_semantics(prim: Usd.Prim, semantic_class: str) -> None:
    """Tag a prim with a semantic class so it shows up in the segmentation maps."""
    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")   # 给这个 prim 挂上语义 API
    sem.CreateSemanticTypeAttr().Set("class")               # 语义类型：class
    sem.CreateSemanticDataAttr().Set(semantic_class)        # 类别值：如 "robot"、"pallet"


def set_pose(
    prim: Usd.Prim,
    *,
    translate: tuple | None = None,
    rotate_xyz: tuple | None = None,
    scale: float | tuple | None = None,
) -> None:
    """Author the prim's pose through translate/orient/scale xform ops.
    
    物理沉降后 PhysX 会把刚体的 xform 栈重写为 translate/orient/scale；这里按 op 名称
    查找/创建对应属性，不再经过 XformCommonAPI 的 rotateXYZ 约定，避免两套旋转表示叠加。
    
    功能：随机化托盘/箱子的位置，相机朝向时，先 GetOrderedXformOps()，查有没有 translate/orient/scale，没有就 Add * Op 再加上 Set 值
    """
    xformable = UsdGeom.Xformable(prim)
    ops = {op.GetOpName(): op for op in xformable.GetOrderedXformOps()}
    if translate is not None:
        translate_op = ops.get("xformOp:translate") or xformable.AddTranslateOp()
        translate_op.Set(Gf.Vec3d(*translate))
    if rotate_xyz is not None:
        orient_op = ops.get("xformOp:orient") or xformable.AddOrientOp()
        # 按 XYZ 顺序（先 X 后 Y 后 Z）组合欧拉角，与 XformCommonAPI.RotationOrderXYZ 一致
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


def randomize_distractors(stage: Usd.Stage, distractor_paths: list[Sdf.Path], rng: Any) -> None:
    """Drop the physics distractors from the air on a ring around the pallet.

    Args:
        stage: Stage that holds the distractor prims.
        distractor_paths: Distractor prim paths to reposition, rotate, scale, and recolor.
        rng: numpy random generator that supplies deterministic samples.

        功能：把所有干扰物重新投放到托盘外围环带的高空，让它们以物理方式下落、翻滚
        （创建时随初次沉降一起落地，此后每次采集前重新投放一轮）。
    """
    count = len(distractor_paths)
    angles = rng.uniform(0.0, 2.0 * math.pi, count)  # 环带角度均匀采样，避免干扰物扎堆
    radii = rng.uniform(DISTRACTOR_RING_RADIUS[0], DISTRACTOR_RING_RADIUS[1], count)  # 离托盘的水平距离
    heights = rng.uniform(DISTRACTOR_DROP_HEIGHT[0], DISTRACTOR_DROP_HEIGHT[1], count)  # 出生高度，落地前自由下落
    rotations = rng.uniform((0.0, 0.0, 0.0), (45.0, 45.0, 360.0), size=(count, 3))  # 欧拉角
    scales = rng.uniform(0.1, 0.2, count)           # 整体缩到 10~20cm
    colors = rng.uniform(0.0, 1.0, size=(count, 3)) # 三个通道随机 → 随机颜色
    for path, angle, radius, height, rotation, scale, color in zip(
        distractor_paths, angles, radii, heights, rotations, scales, colors
    ):
        prim = stage.GetPrimAtPath(path)
        set_pose(
            prim,
            translate=(radius * math.cos(angle), radius * math.sin(angle), height),
            rotate_xyz=rotation,
            scale=float(scale),
        )
        UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*color)])


def randomize_dome_light(stage: Usd.Stage, texture_urls: list[str], rng: Any) -> None:
    """Randomize the dome light texture and intensity.

    Args:
        stage: Stage that holds the dome light prim.
        texture_urls: Candidate HDR texture URLs from which to select.
        rng: numpy random generator that selects the texture and intensity.
    """
    texture_url = texture_urls[int(rng.integers(0, len(texture_urls)))]
    intensity = float(rng.uniform(500.0, 900.0))
    dome_light = stage.GetPrimAtPath(DOME_LIGHT_PATH)
    dome_light.GetAttribute("inputs:texture:file").Set(Sdf.AssetPath(texture_url))
    dome_light.GetAttribute("inputs:intensity").Set(intensity)


def create_pallet_materials(stage: Usd.Stage, rng: Any) -> list[UsdShade.Material]:
    """Create random UsdPreviewSurface materials for the pallet.

    Args:
        stage: Stage on which to define the materials.
        rng: numpy random generator that samples the color and surface parameters.

    Returns:
        Materials that bind to the pallet meshes at capture time.
    """
    materials = []
    for i in range(5):
        mat_path = f"/SDG/Materials/PalletMaterial_{i}"
        material = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, mat_path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = rng.uniform((0.45, 0.3, 0.15), (0.95, 0.85, 0.55), size=3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rng.uniform(0.45, 0.95)))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(rng.uniform(0.0, 0.05)))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials.append(material)
    return materials


def randomize_pallet(stage: Usd.Stage, pallet_mesh_paths: list[Sdf.Path], materials: list[UsdShade.Material], rng: Any) -> None:
    """Randomize the pallet material.

    Args:
        stage: Stage that holds the pallet meshes.
        pallet_mesh_paths: Pallet mesh prim paths whose material binding should be changed.
        materials: Candidate materials from which to select.
        rng: numpy random generator that selects the material.
    """
    material = materials[int(rng.integers(0, len(materials)))]
    for path in pallet_mesh_paths:
        prim = stage.GetPrimAtPath(path)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def randomize_camera(stage: Usd.Stage, look_at: tuple, rng: Any) -> None:
    """Randomize the camera pose while keeping it aimed at the target.

    Args:
        stage: Stage that holds the camera prim.
        look_at: World-space target toward which to orient the camera.
        rng: numpy random generator that samples the camera pose.
    """
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    radius = float(rng.uniform(2.6, 3.4))
    eye = Gf.Vec3d(
        radius * math.cos(theta),
        radius * math.sin(theta),
        float(rng.uniform(1.4, 2.2)),
    )
    target = Gf.Vec3d(*look_at)
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    forward = (target - eye).GetNormalized()
    right = Gf.Cross(forward, up).GetNormalized()
    up_corrected = Gf.Cross(right, forward)
    # Usd 相机沿本地 -Z 观察；Gf 采用行向量约定，前三行为本地轴的世界方向，第四行为位置
    matrix = Gf.Matrix4d()
    matrix.SetRow(0, Gf.Vec4d(right[0], right[1], right[2], 0.0))
    matrix.SetRow(1, Gf.Vec4d(up_corrected[0], up_corrected[1], up_corrected[2], 0.0))
    matrix.SetRow(2, Gf.Vec4d(-forward[0], -forward[1], -forward[2], 0.0))
    matrix.SetRow(3, Gf.Vec4d(eye[0], eye[1], eye[2], 1.0))
    camera_prim = stage.GetPrimAtPath(CAMERA_PATH)
    xformable = UsdGeom.Xformable(camera_prim)
    transform_op = next((op for op in xformable.GetOrderedXformOps() if op.GetOpName() == "xformOp:transform"), None)
    if transform_op is None:
        transform_op = xformable.AddTransformOp()
    transform_op.Set(matrix)


def randomize_boxes(stage: Usd.Stage, box_paths: list[Sdf.Path], start_height: float, rng: Any) -> None:
    """Randomize box poses before dropping them onto the pallet.

    Args:
        stage: Stage that holds the box prims.
        box_paths: Box prim paths to arrange above the pallet.
        start_height: World-space height assigned to the first box.
        rng: numpy random generator that samples lateral offsets and rotations.
    """
    for i, path in enumerate(box_paths):
        lateral_range = 0.4
        height = start_height + 0.2 * i
        tilt_range = 15.0
        set_pose(
            stage.GetPrimAtPath(path),
            translate=(
                float(rng.uniform(-lateral_range, lateral_range)),
                float(rng.uniform(-lateral_range, lateral_range)),
                height,
            ),
            rotate_xyz=(
                float(rng.uniform(0.0, tilt_range)),
                float(rng.uniform(0.0, tilt_range)),
                float(rng.uniform(0.0, 360.0)),
            ),
        )


def create_boxes(stage: Usd.Stage, assets_root_path: str, physics_scene_path: str) -> list[Sdf.Path]:
    """Create the drop boxes with colliders on their meshes and one rigid body per box root."""
    cardbox_url = assets_root_path + "/Isaac/Environments/Simple_Warehouse/Props/SM_CardBoxD_04.usd"
    box_paths = []
    for i in range(NUM_DROP_BOXES):
        box_prim = add_reference_to_stage(usd_path=cardbox_url, prim_path=f"/SDG/Assets/Box_{i}")
        # The referenced box has mesh children, so set a simple box collider on each mesh.
        for child_prim in Usd.PrimRange(box_prim):
            if child_prim.IsA(UsdGeom.Mesh):
                rep.functional.physics.apply_collider(child_prim, approximation="boundingCube")
                define_semantics(child_prim, "cardbox")
        # 刚体加在箱子的根 Xform 上；PhysX 会把子 Mesh 的碰撞体自动挂到该刚体
        rep.functional.physics.apply_rigid_body(box_prim, with_collider=False, physics_scene=physics_scene_path)
        box_paths.append(box_prim.GetPath())
    return box_paths


def create_distractors(stage: Usd.Stage, physics_scene_path: str) -> list[Sdf.Path]:
    """Create primitive distractors as dynamic rigid bodies that get dropped into the scene."""
    distractor_paths = []

    def add(prim: Usd.Prim) -> None:
        define_semantics(prim, "distractor")
        # 与箱子相同套路：每个几何体单独加碰撞体，刚体加在 prim 自身上（干扰物本身就是根 prim）
        rep.functional.physics.apply_collider(prim, approximation="convexHull")
        rep.functional.physics.apply_rigid_body(prim, with_collider=False, physics_scene=physics_scene_path)
        distractor_paths.append(prim.GetPath())

    for i in range(NUM_PRIM_DISTRACTORS):
        cube = UsdGeom.Cube.Define(stage, f"/SDG/Assets/Distractors/DistractorCube_{i}")
        cube.CreateSizeAttr(1.0)
        add(cube.GetPrim())

        sphere = UsdGeom.Sphere.Define(stage, f"/SDG/Assets/Distractors/DistractorSphere_{i}")
        sphere.CreateRadiusAttr(0.5)
        add(sphere.GetPrim())

        cylinder = UsdGeom.Cylinder.Define(stage, f"/SDG/Assets/Distractors/DistractorCylinder_{i}")
        cylinder.CreateRadiusAttr(0.5)
        cylinder.CreateHeightAttr(1.0)
        add(cylinder.GetPrim())

        cone = UsdGeom.Cone.Define(stage, f"/SDG/Assets/Distractors/DistractorCone_{i}")
        cone.CreateRadiusAttr(0.5)
        cone.CreateHeightAttr(1.0)
        add(cone.GetPrim())
    return distractor_paths


def ensure_physics_scene(stage: Usd.Stage) -> str:
    """Return the stage's physics scene path, defining one if missing.

    4.5 的 apply_rigid_body 必须显式传 physics_scene（不传时它会把 [None] 传给
    SetTargets 并抛 Boost.Python.ArgumentError），所以这里要拿到场景路径。
    """
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            return str(prim.GetPath())
    scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
    return str(scene.GetPath())


def ensure_ground_collider(stage: Usd.Stage) -> None:
    """Add an invisible collision ground at z=0 under the whole scene.

    Grid 环境的可见网格只是渲染用，不带碰撞体；干扰物落地需要一块真实的物理地面，
    否则会直接穿过网格坠入虚空。可见性不影响 PhysX，隐藏后只保留碰撞。
    """
    ground = UsdGeom.Cube.Define(stage, GROUND_COLLIDER_PATH)
    ground.CreateSizeAttr(1.0)
    set_pose(ground.GetPrim(), translate=(0.0, 0.0, -0.05), scale=(200.0, 200.0, 0.1))
    rep.functional.physics.apply_collider(ground.GetPrim(), approximation="boundingCube")
    UsdGeom.Imageable(ground.GetPrim()).MakeInvisible()


def teleport_physx_rigid_body(stage: Usd.Stage, prim_path: Sdf.Path) -> None:
    """Copy the prim's authored USD pose directly into its PhysX rigid body.

    4.5 在暂停/直接步进状态下不会把 USD 的 xform 改动同步进 PhysX（实测传送被忽略），
    所以重投放要用 tensor API 传送到 PhysX 层；不这么做物理还是会从旧姿态开始模拟。
    注意：不能跨 workflow 缓存 view——第二个 workflow 换 stage 后旧 view 的 backend 会失效，
    所以每次传送都按当前 stage 新建。
    """
    prim = stage.GetPrimAtPath(prim_path)
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    position = matrix.ExtractTranslation()
    quat = matrix.ExtractRotationQuat()
    imaginary = quat.GetImaginary()
    data = np.array(
        [[position[0], position[1], position[2], imaginary[0], imaginary[1], imaginary[2], quat.GetReal()]],
        dtype=np.float32,
    )
    indices = np.array([0], dtype=np.uint32)
    sim_view = create_simulation_view("numpy")
    rigid_body_view = sim_view.create_rigid_body_view(str(prim_path))
    rigid_body_view.set_transforms(data, indices)


def writeback_physx_poses(stage: Usd.Stage, prim_paths: list[Sdf.Path]) -> None:
    """Copy PhysX rigid-body poses into USD after physics-only stepping.

    rep.functional.physics.simulate() 直接调用 IPhysx 接口，不经过 omni.physx 的 USD 写回，
    结果只在 PhysX 内部；不手动同步的话渲染读到的还是沉降前的姿态。
    场景层级（/SDG 等）均为单位变换，PhysX 的全局位姿可直接作为本地 op 值写入。
    
    功能：物理沉降后把 PhysX 位姿写回 USD——就是重新包一次 Xformable、重新按名字拿 op。
    这也是脚本头注释"根因 6"的来源：PhysX 会重写 xform 栈，旧的 op 句柄会失效，所以每次按路径重新取，而不能缓存。
    """
    physx = omni.physx.get_physx_interface()
    for path in prim_paths:
        info = physx.get_rigidbody_transformation(str(path))
        if not info.get("ret_val"):
            continue
        xformable = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        ops = {op.GetOpName(): op for op in xformable.GetOrderedXformOps()}
        translate_op = ops.get("xformOp:translate") or xformable.AddTranslateOp()
        orient_op = ops.get("xformOp:orient") or xformable.AddOrientOp()
        translate_op.Set(Gf.Vec3d(*info["position"]))
        x, y, z, w = info["rotation"]
        orient_op.Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))


def settle_boxes(
    stage: Usd.Stage,
    dynamic_paths: list[Sdf.Path],
    physics_only: bool,
    physics_dt: float,
    timeline: Any,
) -> None:
    """Run the drop simulation for NUM_SIMULATION_FRAMES steps.

    ``dynamic_paths`` 覆盖全部动态刚体（箱子和干扰物）：
    - physics_only 分支在步进后把它们在 PhysX 里的位姿统一写回 USD；
    - rendered 分支直接播放 timeline 让 PhysX + 渲染一起推进。
    """
    if physics_only:
        # 让 PhysX 先同步刚创建/修改的场景结构，再做免渲染步进
        simulation_app.update()
        print(f"[SDG] Settling {NUM_SIMULATION_FRAMES} physics steps (physics only)")
        rep.functional.physics.simulate(time=NUM_SIMULATION_FRAMES * physics_dt, step_dt=physics_dt)
        writeback_physx_poses(stage, dynamic_paths)
    else:
        print(f"[SDG] Settling {NUM_SIMULATION_FRAMES} frames (rendered)")
        timeline.play()
        for frame in range(NUM_SIMULATION_FRAMES):
            simulation_app.update()
            if (frame + 1) % 10 == 0:
                print(f"[SDG] Settle frame {frame + 1}/{NUM_SIMULATION_FRAMES}")
        timeline.pause()


def run_workflow(*, physics_only: bool, num_captures: int) -> None:
    """Run the pallet drop SDG workflow.

    When ``physics_only`` is ``True``, box drops are settled with physics-only
    stepping and intermediate frames are not rendered.

    Args:
        physics_only: Whether to suppress rendering while the boxes settle.
        num_captures: Number of randomized, settled scenes to capture.
    """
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
    simulation_app.update()
    physics_scene_path = ensure_physics_scene(stage)

    # Disable automatic capture so only explicit `step()` calls write frames.
    rep.orchestrator.set_capture_on_play(False)

    # Set DLSS to Quality mode to reduce low-resolution SDG rendering artifacts.
    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)

    # Seed the randomizer so re-running the script is reproducible.
    # 注意：4.5 的 rep.rng.ReplicatorRNG 独立使用时内部 generator 不初始化（恒为 None），直接用 numpy
    rng = np.random.default_rng(seed=42)
    timeline = omni.timeline.get_timeline_interface()
    physics_dt = SimulationManager.get_physics_dt() or 1.0 / 60.0

    # Create a dome light which will be randomized by texture and brightness.
    UsdGeom.Xform.Define(stage, "/SDG")
    UsdGeom.Scope.Define(stage, "/SDG/Lights")
    dome_texture_urls = [
        assets_root_path + "/NVIDIA/Assets/Skies/Indoor/autoshop_01_4k.hdr",
        assets_root_path + "/NVIDIA/Assets/Skies/Indoor/carpentry_shop_01_4k.hdr",
        assets_root_path + "/NVIDIA/Assets/Skies/Indoor/wooden_lounge_4k.hdr",
    ]
    dome_light = UsdLux.DomeLight.Define(stage, DOME_LIGHT_PATH)
    dome_light.CreateIntensityAttr(700.0)
    dome_light.CreateTextureFileAttr(Sdf.AssetPath(dome_texture_urls[0]))
    randomize_dome_light(stage, dome_texture_urls, rng=rng)

    # Create a pallet with collision to drop boxes onto, its materials will be randomized.
    UsdGeom.Scope.Define(stage, "/SDG/Assets")
    UsdGeom.Scope.Define(stage, "/SDG/Materials")
    pallet_url = assets_root_path + "/Isaac/Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd"
    pallet_prim = add_reference_to_stage(usd_path=pallet_url, prim_path="/SDG/Assets/Pallet")
    define_semantics(pallet_prim, "pallet")
    pallet_mesh_paths = []
    for prim in Usd.PrimRange(pallet_prim):
        if prim.IsA(UsdGeom.Mesh):
            rep.functional.physics.apply_collider(prim, approximation="convexHull")
            define_semantics(prim, "pallet")
            pallet_mesh_paths.append(prim.GetPath())
    rep.functional.physics.apply_rigid_body(
        pallet_prim, with_collider=False, kinematicEnabled=True, physics_scene=physics_scene_path
    )
    pallet_materials = create_pallet_materials(stage, rng=rng)
    randomize_pallet(stage, pallet_mesh_paths, pallet_materials, rng=rng)

    # 补一块不可见的碰撞地面：Grid 环境的可视网格不带碰撞，干扰物落地需要它
    ensure_ground_collider(stage)

    # Create primitive distractors (dynamic rigid bodies) to drop around the scene.
    UsdGeom.Scope.Define(stage, "/SDG/Assets/Distractors")
    distractor_paths = create_distractors(stage, physics_scene_path)
    randomize_distractors(stage, distractor_paths, rng=rng)

    # Create boxes with rigid body dynamics to randomly drop onto the pallet.
    box_paths = create_boxes(stage, assets_root_path, physics_scene_path)
    randomize_boxes(stage, box_paths, start_height=0.3, rng=rng)

    # Drop the boxes and the distractors.
    settle_boxes(stage, box_paths + distractor_paths, physics_only, physics_dt, timeline)

    # Setup SDG.
    UsdGeom.Xform.Define(stage, "/SDG/Cameras")
    cam = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * RESOLUTION[1] / RESOLUTION[0])
    cam.CreateClippingRangeAttr(Gf.Vec2f(1.0, 1000000.0))
    rp = rep.create.render_product(str(cam.GetPath()), RESOLUTION, name="rp_distractors")
    # Disable render products by default and only enable them at capture time.
    rp.hydra_texture.set_updates_enabled(False)

    # Attach a `BasicWriter` to save the data
    backend = rep.backends.get("DiskBackend")
    # 输出固定写到脚本所在目录，不随启动终端的工作目录漂移
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), f"_out_distractors_{'physics' if physics_only else 'render'}"
    )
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
        randomize_dome_light(stage, dome_texture_urls, rng=rng)
        randomize_distractors(stage, distractor_paths, rng=rng)
        randomize_pallet(stage, pallet_mesh_paths, pallet_materials, rng=rng)

        # Re-drop one box so each capture has a slightly different physical arrangement.
        box_path = box_paths[int(rng.integers(0, len(box_paths)))]
        randomize_boxes(stage, [box_path], start_height=1.2, rng=rng)
        # USD 改动不会同步进 PhysX，必须用 tensor API 把新姿态直接传送给刚体
        teleport_physx_rigid_body(stage, box_path)
        for distractor_path in distractor_paths:
            teleport_physx_rigid_body(stage, distractor_path)
        settle_boxes(stage, box_paths + distractor_paths, physics_only, physics_dt, timeline)

        # Sample a new camera position on a small orbit while looking at the pallet.
        randomize_camera(stage, look_at=(0, 0, 0.4), rng=rng)

        # Enable rendering only for the capture step to avoid extra GPU work.
        rp.hydra_texture.set_updates_enabled(True)
        if physics_only:
            # Reset DLSS history after physics-only settling to avoid ghosting on capture
            carb.settings.get_settings().set("/rtx-transient/post/dlss/forceParamReset", True)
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
    # 关闭 fabric：让 USD 成为唯一真源（enable_fabric(False) 会打开 /physics/updateToUsd）。
    # 开启 fabric 时渲染读 fabric，而 physics-only 模式的直接步进结果写不进 USD，三方状态会不一致；
    # 关闭后 rendered 模式由 Kit 步进循环写回 USD，physics-only 模式在 settle_boxes 里手动写回。
    SimulationManager.enable_fabric(False)
    print("[SDG] Running workflow and rendering physics simulation frames")
    run_workflow(physics_only=False, num_captures=num_captures)
    print("[SDG] Running workflow without rendering physics simulation frames")
    run_workflow(physics_only=True, num_captures=num_captures)


run_workflows(args.num_captures)
