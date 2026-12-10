# some_tests

Isaac Sim 学习过程中的练习代码，按周组织。

## 目录结构

```text
some_tests/
├── README.md
├── isaac_scripts/                          第 6 周：Standalone Application
│   ├── my_standalone.py                    Isaac Sim「无界面」模式，遥控仿真器工作并保存渲染图
│   └── output_images/                      渲染输出
│       ├── metadata.txt
│       └── rgb_0000.png / rgb_0001.png / rgb_0002.png
├── sdg_scripts/                            第 7 周：合成数据生成（SDG）
│   ├── sdg_practice.py                     Annotator（标注器）+ Writer（写入器）的最小可用 SDG 流程
│   ├── _week7_sdg_output/                  采集结果
│   │   ├── metadata.txt
│   │   ├── rgb_0000.png
│   │   ├── semantic_segmentation_0000.png
│   │   └── semantic_segmentation_labels_0000.json
│   ├── sdg_robot.py                        Franka 机器人渲染：加载机器人并打语义标签，输出 RGB 与语义分割图
│   └── _sdg_robot_output/                  机器人渲染结果
│       ├── metadata.txt
│       ├── rgb_0000.png
│       ├── semantic_segmentation_0000.png
│       └── semantic_segmentation_labels_0000.json
└── sdg_workflow_example/                   第 8 周：SDG Workflow 官方示例（5.x 原版 + 注释）
    ├── physics_settling.py                 官方托盘坠落物理堆叠流程（5.x 原版，附参数/隐患注释）
    ├── physics_settling_original_5x.py.bak physics_settling 的无注释原版备份
    ├── collision_checked.py                官方碰撞检测式托盘堆箱流程（5.x 原版，附参数/隐患注释）
    └── collision_checked_original_5x.py.bak collision_checked 的无注释原版备份
```

`sdg_workflow_example` 运行后会生成 `_out_workflow_01_render/`、`_out_workflow_01_physics/`、`_out_workflow_02/` 输出目录（内容为 RGB、语义分割图与 metadata），此处不展开。

## 任务说明

| 周次 | 目录 | 内容 |
| :--: | --- | --- |
| 第 6 周 | `isaac_scripts/` | standalone application 是 Isaac Sim 的「无界面」工作模式，遥控仿真器工作，并保存渲染图 |
| 第 7 周 | `sdg_scripts/` | 理解 Annotator（标注器）与 Writer（写入器），完成一个最小可用的 SDG（合成数据生成）流程；并渲染 Franka 机器人（RGB + 语义分割） |
| 第 8 周 | `sdg_workflow_example/` | SDG Workflow：研读官方 `physics_settling` 与 `collision_checked` 示例（5.x 原版 + 参数/关键逻辑/4.5 隐患注释）；4.5 可运行移植版见提交 72f1038 |

## 运行方式

所有脚本都用 Isaac Sim 4.5 自带的 Python 运行，无需打开图形界面：

```bat
D:\isaac-sim-standalone-4.5.0-windows-x86_64\python.bat D:\projects\sdg_scripts\sdg_practice.py
D:\isaac-sim-standalone-4.5.0-windows-x86_64\python.bat D:\projects\sdg_scripts\sdg_robot.py
```

脚本中通过 `extra_args=["--/app/vulkan=false"]` 强制使用 D3D12 渲染后端，避免 Vulkan 在部分显卡驱动上启动崩溃。

`sdg_robot.py` 会从 Isaac 云端资产库加载 Franka 机器人（首次运行需联网下载，耗时稍长）：加载后包装为关节体、为机器人所有 Mesh 打上 `class: robot` 语义标签，再加地面和灯光，用靠近机器人的相机渲染一帧 RGB 图与彩色语义分割图。

`sdg_workflow_example` 中两个脚本为官方 5.x 原版代码（参数说明、关键逻辑与在 4.5 上的隐患均以注释标注）：

- `physics_settling.py`：托盘上抛箱坠落堆叠，分「渲染回放」「纯物理」两种模式各采集一轮（各 5 帧，`--num-captures N` 可调）；
- `collision_checked.py`：随机场景中碰撞检查式散布托盘与箱堆，每帧随机化相机视角（默认 5 帧）。

注意：这两个脚本按 5.x API 编写，在本机 Isaac Sim 4.5 上直接运行会静默失败、无输出；4.5 可用移植版可参见提交 72f1038：`git show 72f1038:sdg_workflow_example/physics_settling.py`。
