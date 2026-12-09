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
└── sdg_scripts/                            第 7 周：合成数据生成（SDG）
    ├── sdg_practice.py                     Annotator（标注器）+ Writer（写入器）的最小可用 SDG 流程
    ├── _week7_sdg_output/                  采集结果
    │   ├── metadata.txt
    │   ├── rgb_0000.png
    │   ├── semantic_segmentation_0000.png
    │   └── semantic_segmentation_labels_0000.json
    ├── sdg_robot.py                        Franka 机器人渲染：加载机器人并打语义标签，输出 RGB 与语义分割图
    └── _sdg_robot_output/                  机器人渲染结果
        ├── metadata.txt
        ├── rgb_0000.png
        ├── semantic_segmentation_0000.png
        └── semantic_segmentation_labels_0000.json
```

## 任务说明

| 周次 | 目录 | 内容 |
| :--: | --- | --- |
| 第 6 周 | `isaac_scripts/` | standalone application 是 Isaac Sim 的「无界面」工作模式，遥控仿真器工作，并保存渲染图 |
| 第 7 周 | `sdg_scripts/` | 理解 Annotator（标注器）与 Writer（写入器），完成一个最小可用的 SDG（合成数据生成）流程；并渲染 Franka 机器人（RGB + 语义分割） |

## 运行方式

三个脚本都用 Isaac Sim 4.5 自带的 Python 运行，无需打开图形界面：

```bat
D:\isaac-sim-standalone-4.5.0-windows-x86_64\python.bat D:\projects\sdg_scripts\sdg_practice.py
D:\isaac-sim-standalone-4.5.0-windows-x86_64\python.bat D:\projects\sdg_scripts\sdg_robot.py
```

脚本中通过 `extra_args=["--/app/vulkan=false"]` 强制使用 D3D12 渲染后端，避免 Vulkan 在部分显卡驱动上启动崩溃；并用 `rep.orchestrator.run(num_frames=1)` 限定只采集一帧。

`sdg_robot.py` 会从 Isaac 云端资产库加载 Franka 机器人（首次运行需联网下载，耗时稍长）：加载后包装为关节体、为机器人所有 Mesh 打上 `class: robot` 语义标签，再加地面和灯光，用靠近机器人的相机渲染一帧 RGB 图与彩色语义分割图。
