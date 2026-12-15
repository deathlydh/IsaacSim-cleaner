"""Reusable OpenUSD PBR material, procedural UV mesh, and PhysX scene helpers for CleanBot S1."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from usd_env import import_pxr


def ensure_cpu_physics_scene(stage: Any, prim_path: str = "/PhysicsScene") -> Any:
    """Author a CPU PhysX scene (`enableGPUDynamics=False`, `broadphaseType='MBP'`)."""
    _Gf, Sdf, _Usd, _UsdGeom, _UsdLux, UsdPhysics, _UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    physics = UsdPhysics.Scene.Define(stage, prim_path)
    physics.CreateGravityDirectionAttr((0.0, 0.0, -1.0))
    physics.CreateGravityMagnitudeAttr(9.81)
    prim = physics.GetPrim()
    prim.AddAppliedSchema("PhysxSceneAPI")
    for name, typ, val in (
        ("broadphaseType", Sdf.ValueTypeNames.Token, "MBP"),
        ("enableGPUDynamics", Sdf.ValueTypeNames.Bool, False),
        ("solverType", Sdf.ValueTypeNames.Token, "TGS"),
        ("timeStepsPerSecond", Sdf.ValueTypeNames.UInt, 200),
    ):
        prim.CreateAttribute(f"physxScene:{name}", typ, custom=False).Set(val)
    return physics


def define_pbr_material(
    stage: Any,
    mat_path: str,
    *,
    albedo_path: str | Path | None = None,
    normal_path: str | Path | None = None,
    roughness_path: str | Path | None = None,
    metallic_path: str | Path | None = None,
    diffuse_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
    metallic: float = 0.0,
    roughness: float = 0.5,
    emissive_color: tuple[float, float, float] | None = None,
    emissive_texture_path: str | Path | None = None,
    emissive_scale: float = 0.6,
    opacity: float = 1.0,
    wrap: str = "repeat",
) -> Any:
    """Create a UsdPreviewSurface PBR material with UsdUVTexture + UsdPrimvarReader_float2."""
    Gf, Sdf, _Usd, _UsdGeom, _UsdLux, _UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    mat = UsdShade.Material.Define(stage, mat_path)
    surf = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")

    def _as_posix(p: str | Path | None) -> str | None:
        if p is None:
            return None
        return p.as_posix() if isinstance(p, Path) else str(p).replace("\\", "/")

    alb_p = _as_posix(albedo_path)
    nrm_p = _as_posix(normal_path)
    rgh_p = _as_posix(roughness_path)
    met_p = _as_posix(metallic_path)
    ems_p = _as_posix(emissive_texture_path)

    needs_uv = any(p is not None for p in (alb_p, nrm_p, rgh_p, met_p, ems_p))
    reader = None
    if needs_uv:
        reader = UsdShade.Shader.Define(stage, f"{mat_path}/StReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def _tex(name: str, asset_path: str, colorspace: str, out_name: str, out_type: Any, scale=None, bias=None):
        t = UsdShade.Shader.Define(stage, f"{mat_path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset_path))
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        if scale is not None:
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
        if bias is not None:
            t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
        t.CreateOutput(out_name, out_type)
        return t

    if alb_p is not None:
        albedo_tex = _tex("AlbedoTex", alb_p, "sRGB", "rgb", Sdf.ValueTypeNames.Float3)
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(albedo_tex.ConnectableAPI(), "rgb")
    else:
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse_color))

    if nrm_p is not None:
        norm_tex = _tex(
            "NormalTex",
            nrm_p,
            "raw",
            "rgb",
            Sdf.ValueTypeNames.Float3,
            scale=(2.0, 2.0, 2.0, 1.0),
            bias=(-1.0, -1.0, -1.0, 0.0),
        )
        surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(norm_tex.ConnectableAPI(), "rgb")

    if rgh_p is not None:
        r_tex = _tex("RoughnessTex", rgh_p, "raw", "r", Sdf.ValueTypeNames.Float)
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(r_tex.ConnectableAPI(), "r")
    else:
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))

    if met_p is not None:
        m_tex = _tex("MetallicTex", met_p, "raw", "r", Sdf.ValueTypeNames.Float)
        surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(m_tex.ConnectableAPI(), "r")
    else:
        surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))

    if ems_p is not None:
        s = float(emissive_scale)
        et = _tex("EmissiveTex", ems_p, "sRGB", "rgb", Sdf.ValueTypeNames.Float3, scale=(s, s, s, 1.0))
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(et.ConnectableAPI(), "rgb")
    elif emissive_color is not None:
        surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive_color))

    if opacity < 1.0:
        surf.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))

    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def uv_box_mesh(
    stage: Any,
    prim_path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    material: Any | None = None,
    *,
    tile_m: float = 1.0,
    solid: bool = False,
    no_shadow: bool = False,
) -> Any:
    """Author a properly UV-mapped box `UsdGeom.Mesh` centered at `center` with dimensions `size`."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    sx, sy, sz = (float(size[0]), float(size[1]), float(size[2]))
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    tm = max(1e-4, float(tile_m))

    # 6 faces x 4 vertices with clean outward normals and scaled UVs
    faces = [
        # +Z top
        ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (sx / tm, sy / tm)),
        # -Z bottom
        ([(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)], (sx / tm, sy / tm)),
        # +X front
        ([(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)], (sy / tm, sz / tm)),
        # -X back
        ([(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)], (sy / tm, sz / tm)),
        # +Y left
        ([(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)], (sx / tm, sz / tm)),
        # -Y right
        ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (sx / tm, sz / tm)),
    ]
    pts = []
    uvs = []
    counts = []
    indices = []
    for verts, (tu, tv) in faces:
        base_i = len(pts)
        for vx, vy, vz in verts:
            pts.append(Gf.Vec3f(cx + vx, cy + vy, cz + vz))
        uvs.extend([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(tu, 0.0), Gf.Vec2f(tu, tv), Gf.Vec2f(0.0, tv)])
        counts.append(4)
        indices.extend([base_i, base_i + 1, base_i + 2, base_i + 3])

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)

    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if solid:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    if no_shadow:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return mesh


def textured_ground_quad(
    stage: Any,
    prim_path: str,
    center_xy: tuple[float, float],
    size_xy: tuple[float, float],
    z: float,
    material: Any,
    *,
    tile_m: float = 2.0,
    solid: bool = False,
    no_shadow: bool = False,
) -> Any:
    """Author a horizontal Z-up textured quad (e.g. floor, zone strip, snow dump base)."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    cx, cy = float(center_xy[0]), float(center_xy[1])
    sx, sy = float(size_xy[0]), float(size_xy[1])
    hx, hy = sx * 0.5, sy * 0.5
    tm = max(1e-4, float(tile_m))

    pts = [
        Gf.Vec3f(cx - hx, cy - hy, float(z)),
        Gf.Vec3f(cx + hx, cy - hy, float(z)),
        Gf.Vec3f(cx + hx, cy + hy, float(z)),
        Gf.Vec3f(cx - hx, cy + hy, float(z)),
    ]
    uvs = [Gf.Vec2f(0.0, 0.0), Gf.Vec2f(sx / tm, 0.0), Gf.Vec2f(sx / tm, sy / tm), Gf.Vec2f(0.0, sy / tm)]

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if solid:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    if no_shadow:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return mesh


def textured_vertical_sign(
    stage: Any,
    prim_path: str,
    center: tuple[float, float, float],
    width_m: float,
    height_m: float,
    facing_yaw_deg: float,
    material: Any,
) -> Any:
    """Author a crisp single-quad vertical sign facing `facing_yaw_deg` (+X at yaw=0)."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    xf = UsdGeom.Xform.Define(stage, prim_path)
    api = UsdGeom.XformCommonAPI(xf)
    api.SetTranslate(Gf.Vec3d(*[float(v) for v in center]))
    api.SetRotate(Gf.Vec3f(0.0, 0.0, float(facing_yaw_deg)))

    hw = float(width_m) * 0.5
    hh = float(height_m) * 0.5
    pts = [
        Gf.Vec3f(0.0, -hw, -hh),
        Gf.Vec3f(0.0, hw, -hh),
        Gf.Vec3f(0.0, hw, hh),
        Gf.Vec3f(0.0, -hw, hh),
    ]
    uvs = [Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)]
    mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/Face")
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return xf


def textured_disc_mesh(
    stage: Any,
    prim_path: str,
    center: tuple[float, float, float],
    radius: float,
    height: float,
    material: Any,
    *,
    segments: int = 28,
    irregularity: float = 0.12,
    seed: int = 7,
    no_shadow: bool = True,
) -> Any:
    """Author an organic flat bevel-edged puddle or ice patch disc mesh with planar UVs."""
    Gf, Sdf, _Usd, UsdGeom, _UsdLux, _UsdPhysics, UsdShade, _UsdSkel, _UsdUtils, _Vt = import_pxr()

    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    r0 = float(radius)
    h = float(height)

    pts = [Gf.Vec3f(cx, cy, cz + h)]
    uvs = [Gf.Vec2f(0.5, 0.5)]
    counts = []
    indices = []

    for i in range(segments):
        th = i * math.tau / segments
        lobe = 1.0 + irregularity * (math.sin(th * 2.0 + seed) * 0.65 + math.cos(th * 3.0 - seed * 0.7) * 0.35)
        ri = r0 * lobe
        px = cx + math.cos(th) * ri
        py = cy + math.sin(th) * ri
        pts.append(Gf.Vec3f(px, py, cz + h * 0.25))
        uvs.append(Gf.Vec2f(0.5 + 0.5 * math.cos(th) * lobe, 0.5 + 0.5 * math.sin(th) * lobe))

    for i in range(segments):
        i1 = 1 + i
        i2 = 1 + ((i + 1) % segments)
        counts.append(3)
        indices.extend([0, i1, i2])

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if no_shadow:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return mesh


def export_stage_with_relative_paths(stage: Any, out_path: Path, root: Path) -> None:
    """Save `stage` to `out_path` with portable `../assets/` and `./` relative asset paths."""
    _Gf, Sdf, _Usd, _UsdGeom, _UsdLux, _UsdPhysics, _UsdShade, _UsdSkel, UsdUtils, _Vt = import_pxr()

    layer = Sdf.Layer.CreateAnonymous(out_path.name)
    layer.TransferContent(stage.GetRootLayer())
    root_posix = root.resolve().as_posix()
    assets_prefix = root_posix + "/assets/"
    scenes_prefix = root_posix + "/scenes/"

    def _rewrite(path: str) -> str:
        norm = path.replace("\\", "/")
        if norm.startswith(assets_prefix):
            return "../assets/" + norm[len(assets_prefix) :]
        if norm.startswith(scenes_prefix):
            return "./" + norm[len(scenes_prefix) :]
        return path

    UsdUtils.ModifyAssetPaths(layer, _rewrite)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(layer.ExportToString().rstrip() + "\n", encoding="utf-8", newline="\n")
