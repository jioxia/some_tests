# ============================================================
# Isaac Sim 最小渲染示例：一盏灯 + 一个立方体 + 一台相机 → 一张 PNG
# 运行方式（在 Isaac Sim 安装目录下执行）：
#   python.bat D:\projects\sim\isaac_scripts\my_standalone.py
# ============================================================

# 从 isaacsim 包导入 SimulationApp：它是启动 Kit 应用的入口，
# 必须放在所有其它 Isaac Sim / omni 模块导入之前。
from isaacsim import SimulationApp

# 启动 Kit 应用实例。headless=True 表示不弹图形界面（后台出图）；
# --/app/vulkan=false 是这台机器的必需参数：headless + Vulkan 会在启动时崩溃。
simulation_app = SimulationApp({"headless": True, "extra_args": ["--/app/vulkan=false"]})

# 下面这些 import 必须放在 SimulationApp(...) 之后，否则 Kit 还没启动、模块不可用。
import os  # 拼输出路径、列目录文件
import omni.usd  # 获取 USD 舞台、定义场景里的物体
import omni.replicator.core as rep  # Replicator：创建渲染产品、把画面写成图片
from pxr import Gf, Sdf, UsdGeom  # Gf=向量/矩阵，Sdf=值类型，UsdGeom=几何/相机

# ==========================================================================================

# 拿到当前 USD 舞台（stage 就是场景树），后面所有物体都定义在它下面。
stage = omni.usd.get_context().get_stage()

# 在 /World 下定义一盏穹顶光（DomeLight），相当于给整个场景打环境光。
dome_light = stage.DefinePrim("/World/DomeLight", "DomeLight")
dome_light.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(500.0) # 设置灯光强度为 500，数值越大越亮。

# 在 /World/Cube 定义一个立方体（默认边长 2 米、中心在原点）。
stage.DefinePrim("/World/Cube", "Cube")

# 相机的 prim 路径，后面创建渲染产品时要用它找到相机。
camera_path = "/World/Camera"
camera_prim = stage.DefinePrim(camera_path, "Camera")   # 在 /World/Camera 定义一个 Camera 类型的 prim。
camera_xform = UsdGeom.Xformable(camera_prim)   # 取相机的 Xformable 接口，用来设置位置和朝向。
camera_xform.ClearXformOpOrder()    # 清空相机已有的变换操作，保证只有下面设置的那一个变换生效。

# 相机位置（世界坐标，单位米）。放远一点，保证 2 米见方的立方体能完整入画。
eye = Gf.Vec3d(4.5, -4.5, 3.5)

target = Gf.Vec3d(0.0, 0.0, 0.0)    # 相机看向的目标点（立方体中心）。
up_world = Gf.Vec3d(0.0, 0.0, 1.0)  # 世界的“上”方向是 +Z。
forward = (target - eye).GetNormalized()    # 用 目标 - 位置 得到相机视线方向，并归一化。
right = Gf.Cross(forward, up_world).GetNormalized() # 视线方向叉乘世界上方向，得到相机的“右”方向。
up = Gf.Cross(right, forward).GetNormalized()   # “右”再叉乘视线方向，得到相机的“上”方向（保证与视线垂直）
# 拼出 camera -> world 的 4x4 变换矩阵：
# 前三行分别是相机的右/上/后方向，最后一行是相机位置。
# 注意：Gf.Matrix4d.SetLookAt() 返回的是 world -> camera 的视图矩阵，
# 直接设给相机 xformOp 会让相机朝向错误（这是原脚本出不了图的原因之一）。
camera_matrix = Gf.Matrix4d(
    right[0], right[1], right[2], 0.0,
    up[0], up[1], up[2], 0.0,
    -forward[0], -forward[1], -forward[2], 0.0,
    eye[0], eye[1], eye[2], 1.0,
)
# 把矩阵写进相机的变换操作（相机在 USD 里默认看向自身 -Z 方向）。
camera_xform.AddTransformOp().Set(camera_matrix)

# 输出图片的宽、高（像素）。
width, height = 512, 512

# 创建渲染产品：把 /World/Camera 的画面按 512x512 输出。
render_product = rep.create.render_product(camera_path, (width, height))

# 从 Replicator 的写出器注册表取 BasicWriter（负责把画面保存成 png 的写出器）。
writer = rep.WriterRegistry.get("BasicWriter")

# 输出目录：脚本所在目录下的 output_images 文件夹。
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_images")
# 目录不存在就创建（exist_ok=True：已存在也不报错）。
os.makedirs(output_dir, exist_ok=True)

# 初始化 writer：指定输出目录，rgb=True 表示保存彩色图。
writer.initialize(output_dir=output_dir, rgb=True)
# 把 writer 挂到渲染产品上，之后每 step 一次就写一张图。
writer.attach([render_product])

# 打印渲染产品和输出目录，方便确认状态。
print(f"[1] render product = {render_product.path}, 输出目录 = {output_dir}")

# 渲染器需要预热：前几帧常常是黑的，先空跑 3 帧再开始存图。
for _ in range(3):
    # 推进 Kit 一帧（这一步会做一次渲染）。
    simulation_app.update()

# 主循环：跑 3 帧，存 3 张图。
for i in range(3):
    # 推进 Kit 一帧，让场景按当前状态渲染。
    simulation_app.update()
    # 触发 Replicator 走一步，把当前帧交给 writer 保存成 png。
    rep.orchestrator.step()
    # 打印当前帧的进度。
    print(f"[2] 第 {i + 1} 帧已写入")

# 收尾：先把 writer 从渲染产品上摘下来，停止继续写图。
writer.detach()
# 销毁渲染产品，释放显存资源。
render_product.destroy()

# 列出输出目录里的文件，确认图片真的生成了。
saved = sorted(os.listdir(output_dir)) if os.path.isdir(output_dir) else []
# 打印文件总数和前几个文件名。
print(f"[3] 共生成 {len(saved)} 个文件: {saved[:6]} ...")

# 关闭 Kit 应用，释放所有资源（最后必须调用，否则进程可能不退出）。
simulation_app.close()