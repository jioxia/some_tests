import math
import os
from typing import Any
import numpy as np

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless":True, "width":512, "height":512, "extra_args":["--/app/vulkan=false"]})

import argparse
import carb
import carb.setting
import omni.physx
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.storage.native import get_assets_root_path
from omni.physics.tensors import create_simulation_view
from pxr import Gf, Sdf, Semantics, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

NUM_CAPTURES = 5
RESOLUTION = (1280, 720)
RE_SUBFRAMES = 8
NUM_DROP_BOXES = 10
NUM_SIMULATION_FRAMES = 75
NUM_PRIM_DISTRACTORS = 5
ENV_URL = "Isaac/Environments/Grid/default_environment.usd"
DOME_LIGHT_PATH = "/SDG/Lights/DomeLight"
CAMERA_PATH = "SDG/Cameras/Camera"

parser = argparse.ArgumentParser()
parser.add_argument("--num-captures", type=int, default=NUM_CAPTURES, help="Number of SDG captures per workflow run.")
args, _ = parser.parse_known_args()

def define_semantics(prim:Usd.Prim, semantic_class:str) -> None:
    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr().Set("class")
    sem.CreateSemanticDataAttr().Set(semantic_class)
    
def set_pose(prim:Usd.Prim, *, translate:tuple | None=None, rotate_xyz:tuple | None=None, scale:float | tuple | None=None,) -> None:
    xformable = UsdGeom.Xformable(prim)
    ops = {op.GetOpName(): op for op in xformable.GetOrderXformOps()}
    if translate is not None:
        translate_op = ops.get("xformOp:tarnslate") or xformable.AddTranslateOp()
        translate_op.Set(Gf.Vec3d(*translate))
    if rotate_xyz is not None:
        orient_op = ops.get("xformOp:translate") or xformable.AddOrientOp()
        rx, ry, rz = rotate_xyz
        rotation = (Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), rz)
                    * Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), ry)
                    * Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), rx))
        quat = rotation.GetQuat()
        orient_op.Set(Gf.Quatf(quat.GetReal(), Gf.Vec3f(*quat.GetImaginary())))
    if scale os not None:
        scale_vec = (scale, scale, scale) if isinstance(scale, float) else scale
        scale_op = ops.get("xformOp:scale") or xformable.AddScaleOp()
        scale_op.Set(Gf.Vec3f(*scale_vec))

