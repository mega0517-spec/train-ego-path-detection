"""Build a JNR C62 steam locomotive, its tender and Suha 43-type coaches in Unreal.

The C62 (4-6-4 "Hudson", 1948) is the real express locomotive that the famous
space-train of Japanese animation was modelled on. This script builds the real
train at 1:1 scale (1 Unreal unit = 1 cm) out of the engine's basic shapes, so
it needs no imported assets. It carries no markings from any film or series.

Run inside the Unreal Editor (5.x) with the "Python Editor Script Plugin" on:
    Tools > Execute Python Script...   or   py "<path>/build_c62_train.py"

Re-running replaces the previously generated actors (Outliner folder C62_Train).

Published prototype figures used: overall length 21,475 mm, height 3,980 mm,
gauge 1,067 mm, driving wheels 1,750 mm, bogie wheels 860 mm, coach 20,000 mm
long and 4,020 mm high. Where no figure is given below (axle positions, cab and
boiler lengths), the layout is estimated from side-view proportions: check it
against a works drawing before using it as a measured reference.
"""

try:
    import unreal
except ImportError:  # lets the geometry be checked outside the editor
    unreal = None

# ----------------------------------------------------------------- settings
ORIGIN = (0.0, 0.0, 0.0)   # world position of the rail top under the front beam
NUM_COACHES = 4
BUILD_TRACK = True
FOLDER = "C62_Train"
MAT_DIR = "/Game/C62_Train/Materials"

# --------------------------------------------------------------- dimensions
GAUGE = 106.7
DRIVER_D = 175.0
BOGIE_D = 86.0
LOCO_LEN = 1290.0
TENDER_LEN = 837.0          # LOCO_LEN + gap + TENDER_LEN = 2147.5
GAP = 20.5
COACH_LEN = 2000.0
COACH_BODY = 1950.0
WHEEL_Y = GAUGE / 2 + 6.5   # wheel centre plane
WHEEL_T = 13.0

# name: (r, g, b, metallic, roughness)
MATERIALS = {
    "LocoBlack": (0.015, 0.015, 0.017, 0.6, 0.45),
    "Steel": (0.45, 0.45, 0.47, 1.0, 0.3),
    "CoachBrown": (0.16, 0.085, 0.055, 0.1, 0.5),
    "RoofGrey": (0.07, 0.07, 0.075, 0.0, 0.8),
    "Glass": (0.03, 0.05, 0.07, 0.3, 0.1),
    "Lamp": (1.0, 0.9, 0.6, 0.0, 0.2),
    "Coal": (0.01, 0.01, 0.01, 0.0, 0.95),
    "Rail": (0.3, 0.27, 0.25, 1.0, 0.4),
    "Sleeper": (0.12, 0.08, 0.05, 0.0, 0.9),
    "Underframe": (0.03, 0.03, 0.03, 0.3, 0.7),
}


# ------------------------------------------------------- geometry builders
# s = distance back from the locomotive's front beam, y = lateral, z = height
# above the rail top (all cm). Each part stores its world-axis extents.
class Spec(list):
    def __init__(self):
        super().__init__()
        self.group = ""

    def _add(self, name, shape, ext, mat, axis="z"):
        self.append({"name": name, "group": self.group, "shape": shape,
                     "ext": ext, "mat": mat, "axis": axis})

    def box(self, name, s0, s1, y0, y1, z0, z1, mat):
        self._add(name, "Cube", (s0, s1, y0, y1, z0, z1), mat)

    def cyl_x(self, name, s0, s1, y, z, dy, dz, mat):
        """Cylinder along the train; dy/dz let it be elliptical (roofs)."""
        self._add(name, "Cylinder",
                  (s0, s1, y - dy / 2, y + dy / 2, z - dz / 2, z + dz / 2), mat, "x")

    def cyl_y(self, name, s, y0, y1, z, dia, mat):
        r = dia / 2
        self._add(name, "Cylinder", (s - r, s + r, y0, y1, z - r, z + r), mat, "y")

    def cyl_z(self, name, s, y, z0, z1, dia, mat):
        r = dia / 2
        self._add(name, "Cylinder", (s - r, s + r, y - r, y + r, z0, z1), mat)

    def ball(self, name, s0, s1, y0, y1, z0, z1, mat):
        self._add(name, "Sphere", (s0, s1, y0, y1, z0, z1), mat)

    def both(self, fn, name, *args, **kw):
        """Call a builder for the left and the right side (mirrors y)."""
        for tag, sign in (("L", 1), ("R", -1)):
            fn(name + "_" + tag, *args, sign=sign, **kw)

    def wheelset(self, name, s, dia, tyre="Steel"):
        z = dia / 2
        self.cyl_y(name + "_Axle", s, -WHEEL_Y, WHEEL_Y, z, 16, "Steel")
        for tag, sign in (("L", 1), ("R", -1)):
            y = sign * WHEEL_Y
            self.cyl_y(f"{name}_Wheel_{tag}", s, y - WHEEL_T / 2, y + WHEEL_T / 2,
                       z, dia, "LocoBlack")
            yt = y + sign * (WHEEL_T / 2 + 0.5)
            self.cyl_y(f"{name}_Tyre_{tag}", s, yt - 0.5, yt + 0.5, z, dia - 14, tyre)
            yf = sign * (GAUGE / 2 - 1.5)
            self.cyl_y(f"{name}_Flange_{tag}", s, yf - 1.5, yf + 1.5, z, dia + 5, "Steel")

    def bogie(self, name, s, wheelbase, frame=True):
        for i, off in enumerate((-wheelbase / 2, wheelbase / 2)):
            self.wheelset(f"{name}_Set{i + 1}", s + off, BOGIE_D)
        if frame:
            for tag, sign in (("L", 1), ("R", -1)):
                y = sign * (WHEEL_Y + 18)
                self.box(f"{name}_Side_{tag}", s - wheelbase / 2 - 40, s + wheelbase / 2 + 40,
                         y - 5, y + 5, 33, 58, "Underframe")
                for j, off in enumerate((-wheelbase / 2, wheelbase / 2)):
                    self.box(f"{name}_Axlebox{j + 1}_{tag}", s + off - 13, s + off + 13,
                             y - 8, y + 8, 30, 56, "Underframe")
            self.box(name + "_Bolster", s - 22, s + 22, -WHEEL_Y - 18, WHEEL_Y + 18,
                     52, 78, "Underframe")


def locomotive(sp):
    sp.group = "Locomotive"
    B = "LocoBlack"
    axle = DRIVER_D / 2
    # frame, front beam, coupler
    sp.box("Frame", 20, LOCO_LEN, -50, 50, 80, 135, B)
    sp.box("FrontBeam", 0, 20, -135, 135, 85, 135, B)
    sp.box("FrontCoupler", -30, 0, -12, 12, 78, 100, "Steel")
    sp.box("FrontDeck", 20, 80, -135, 135, 135, 141, B)
    sp.cyl_y("FeedwaterHeater", 45, -75, 75, 163, 42, B)
    # boiler
    sp.cyl_x("Smokebox", 80, 270, 0, 263, 184, 184, B)
    sp.ball("SmokeboxDoor", 68, 92, -78, 78, 185, 341, B)
    sp.cyl_x("SmokeboxSaddle", 150, 250, 0, 150, 120, 60, B)
    sp.cyl_x("Boiler", 270, 880, 0, 263, 190, 190, B)
    for i, s in enumerate((330, 450, 570, 690, 810)):
        sp.cyl_x(f"BoilerBand{i + 1}", s - 2, s + 2, 0, 263, 192, 192, B)
    sp.box("Firebox", 880, 1085, -112, 112, 150, 300, B)
    sp.cyl_x("FireboxTop", 880, 1085, 0, 280, 224, 160, B)
    sp.box("Ashpan", 900, 1070, -80, 80, 95, 150, B)
    # boiler fittings
    sp.cyl_z("Chimney", 165, 0, 345, 398, 52, B)
    sp.cyl_z("ChimneyCap", 165, 0, 392, 398, 60, B)
    sp.ball("Dome", 420, 660, -48, 48, 320, 396, B)
    sp.cyl_x("Headlight", 78, 100, 0, 372, 34, 34, B)
    sp.cyl_x("HeadlightLens", 76, 79, 0, 372, 28, 28, "Lamp")
    sp.cyl_z("Whistle", 720, 30, 355, 385, 8, "Steel")
    for tag, sign in (("L", 1), ("R", -1)):
        sp.cyl_z("SafetyValve_" + tag, 850, sign * 14, 355, 380, 10, "Steel")
        y = sign * 127
        sp.box("RunningBoard_" + tag, 80, 1085, y - 13, y + 13, 196, 201, B)
        sp.box("RunningBoardValance_" + tag, 80, 1085, y + 10, y + 13, 180, 196, B)
        y = sign * 133
        sp.box("SmokeDeflector_" + tag, 55, 265, y - 1.5, y + 1.5, 201, 352, B)
        sp.cyl_x("AirTank_" + tag, 560, 800, sign * 118, 176, 36, 36, B)
        sp.cyl_x("Handrail_" + tag, 100, 1070, sign * 97, 290, 3, 3, "Steel")
        # cylinders and motion
        y = sign * 104
        sp.cyl_x("Cylinder_" + tag, 205, 320, y, axle, 62, 62, B)
        sp.cyl_x("ValveChest_" + tag, 195, 330, y, axle + 46, 34, 34, B)
        y = sign * 96
        sp.cyl_x("PistonRod_" + tag, 320, 440, y, axle, 8, 8, "Steel")
        sp.box("Crosshead_" + tag, 425, 455, y - 5, y + 5, axle - 10, axle + 14, "Steel")
        sp.box("SlideBar_" + tag, 325, 470, y - 4, y + 4, axle + 14, axle + 20, "Steel")
        sp.box("MainRod_" + tag, 440, 760, y - 2.5, y + 2.5, axle - 37, axle - 22, "Steel")
        y = sign * 86
        sp.box("SideRod_" + tag, 545, 975, y - 2.5, y + 2.5, axle - 37, axle - 23, "Steel")
        for i, s in enumerate((560, 760, 960)):
            sp.cyl_y(f"CrankPin{i + 1}_{tag}", s, min(y, sign * 100), max(y, sign * 100),
                     axle - 30, 12, "Steel")
        sp.box("Step_" + tag, 1100, 1140, sign * 125 - 14, sign * 125 + 14, 40, 44, B)
    # wheels: 4-6-4
    sp.bogie("LeadingBogie", 255, 220, frame=False)
    for i, s in enumerate((560, 760, 960)):
        sp.wheelset(f"Driver{i + 1}", s, DRIVER_D)
    sp.bogie("TrailingBogie", 1150, 130)
    # cab
    sp.box("Cab", 1085, LOCO_LEN, -140, 140, 135, 345, B)
    sp.cyl_x("CabRoof", 1070, LOCO_LEN + 15, 0, 340, 290, 84, B)
    for tag, sign in (("L", 1), ("R", -1)):
        y = sign * 140
        sp.box("CabWindow1_" + tag, 1105, 1170, y - 1, y + 1, 255, 320, "Glass")
        sp.box("CabWindow2_" + tag, 1185, 1250, y - 1, y + 1, 255, 320, "Glass")
        sp.box("CabFrontWindow_" + tag, 1084, 1086, sign * 108 - 18, sign * 108 + 18,
               300, 335, "Glass")


def tender(sp):
    sp.group = "Tender"
    B = "LocoBlack"
    s0 = LOCO_LEN + GAP
    s1 = s0 + TENDER_LEN
    sp.box("Drawbar", LOCO_LEN - 20, s0 + 20, -8, 8, 88, 100, "Steel")
    sp.box("Frame", s0, s1, -120, 120, 95, 125, "Underframe")
    sp.box("Tank", s0, s1, -140, 140, 125, 325, B)
    sp.box("CoalBoards", s0 + 30, s0 + 430, -128, 128, 325, 352, B)
    sp.ball("Coal", s0 + 40, s0 + 420, -120, 120, 300, 372, "Coal")
    sp.cyl_z("WaterFiller", s1 - 150, 0, 325, 340, 50, B)
    sp.box("RearBeam", s1, s1 + 10, -135, 135, 85, 130, B)
    sp.box("RearCoupler", s1 + 10, s1 + 35, -12, 12, 78, 100, "Steel")
    sp.cyl_x("RearLamp", s1 - 2, s1 + 12, 100, 300, 20, 20, "Lamp")
    sp.bogie("Bogie1", s0 + 200, 180)
    sp.bogie("Bogie2", s0 + 637, 180)


def coach(sp, index):
    sp.group = f"Coach{index + 1}"
    s0 = LOCO_LEN + GAP + TENDER_LEN + GAP + index * COACH_LEN
    b0 = s0 + (COACH_LEN - COACH_BODY) / 2
    b1 = b0 + COACH_BODY
    mid = s0 + COACH_LEN / 2
    hw = 140.25  # half body width (2,805 mm body)
    sp.box("Body", b0, b1, -hw, hw, 115, 345, "CoachBrown")
    sp.cyl_x("Roof", b0, b1, 0, 338, 2 * hw + 6, 120, "RoofGrey")
    sp.box("Underframe", b0, b1, -120, 120, 95, 115, "Underframe")
    for i in range(4):
        s = b0 + 380 + i * 400
        sp.cyl_z(f"Ventilator{i + 1}", s, 0, 394, 402, 40, "RoofGrey")
    for tag, sign in (("L", 1), ("R", -1)):
        y = sign * hw
        for i in range(11):
            s = b0 + 190 + i * 145
            sp.box(f"Window{i + 1:02d}_{tag}", s, s + 100, y - 1, y + 1, 215, 300, "Glass")
        for j, s in enumerate((b0 + 45, b1 - 115)):
            sp.box(f"Door{j + 1}_{tag}", s, s + 70, y - 1.5, y + 1.5, 118, 305, "Underframe")
            sp.box(f"DoorWindow{j + 1}_{tag}", s + 15, s + 55, y - 2, y + 2, 225, 295, "Glass")
        sp.box("WaistBand_" + tag, b0, b1, y - 0.8, y + 0.8, 205, 209, "Underframe")
    sp.box("Battery", mid - 150, mid - 30, -110, -50, 55, 95, "Underframe")
    sp.cyl_x("AirReservoir", mid + 30, mid + 180, 80, 72, 36, 36, "Underframe")
    sp.box("WaterTank", mid + 220, mid + 340, -60, 60, 60, 95, "Underframe")
    for j, (s, d) in enumerate(((b0, -1), (b1, 1))):
        sp.box(f"Gangway{j + 1}", min(s, s + d * 22), max(s, s + d * 22), -45, 45, 118, 320,
               "Underframe")
        sp.box(f"Coupler{j + 1}", min(s, s + d * 35), max(s, s + d * 35), -12, 12, 78, 100,
               "Steel")
    sp.bogie("Bogie1", mid - 700, 245)
    sp.bogie("Bogie2", mid + 700, 245)


def track(sp, length):
    sp.group = "Track"
    s0, s1 = -300.0, length + 300.0
    for tag, sign in (("L", 1), ("R", -1)):
        y = sign * (GAUGE / 2 + 3.25)
        sp.box("Rail_" + tag, s0, s1, y - 3.25, y + 3.25, -15, 0, "Rail")
    n = int((s1 - s0) / 64)
    for i in range(n + 1):
        s = s0 + i * 64
        sp.box(f"Sleeper{i:03d}", s - 10, s + 10, -105, 105, -29, -15, "Sleeper")


def build_spec(num_coaches=NUM_COACHES, with_track=BUILD_TRACK):
    sp = Spec()
    locomotive(sp)
    tender(sp)
    for i in range(num_coaches):
        coach(sp, i)
    if with_track:
        track(sp, train_length(num_coaches))
    return sp


def train_length(num_coaches=NUM_COACHES):
    return LOCO_LEN + GAP + TENDER_LEN + (GAP + num_coaches * COACH_LEN if num_coaches else 0)


# ------------------------------------------------------------ Unreal side
def _material(name):
    path = f"{MAT_DIR}/M_{name}"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        return unreal.EditorAssetLibrary.load_asset(path)
    r, g, b, metallic, roughness = MATERIALS[name]
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        "M_" + name, MAT_DIR, unreal.Material, unreal.MaterialFactoryNew())
    mel = unreal.MaterialEditingLibrary
    col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -400, 0)
    col.set_editor_property("constant", unreal.LinearColor(r, g, b, 1.0))
    mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)
    if name == "Lamp":
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    for value, prop, row in ((metallic, unreal.MaterialProperty.MP_METALLIC, 200),
                             (roughness, unreal.MaterialProperty.MP_ROUGHNESS, 300)):
        node = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, row)
        node.set_editor_property("r", value)
        mel.connect_material_property(node, "", prop)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_asset(path)
    return mat


def _transform(part):
    s0, s1, y0, y1, z0, z1 = part["ext"]
    loc = unreal.Vector(ORIGIN[0] - (s0 + s1) / 2, ORIGIN[1] + (y0 + y1) / 2,
                        ORIGIN[2] + (z0 + z1) / 2)
    dx, dy, dz = (s1 - s0) / 100, (y1 - y0) / 100, (z1 - z0) / 100
    if part["axis"] == "x":    # local Z -> world X, local X -> world Z
        return loc, unreal.Rotator(roll=0, pitch=90, yaw=0), unreal.Vector(dz, dy, dx)
    if part["axis"] == "y":    # local Z -> world Y, local Y -> world Z
        return loc, unreal.Rotator(roll=90, pitch=0, yaw=0), unreal.Vector(dx, dz, dy)
    return loc, unreal.Rotator(roll=0, pitch=0, yaw=0), unreal.Vector(dx, dy, dz)


def build():
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    spec = build_spec()
    with unreal.ScopedEditorTransaction("Build C62 train"):
        for old in actors.get_all_level_actors():
            if str(old.get_folder_path()).startswith(FOLDER):
                actors.destroy_actor(old)
        meshes = {n: unreal.EditorAssetLibrary.load_asset(f"/Engine/BasicShapes/{n}")
                  for n in ("Cube", "Cylinder", "Sphere")}
        mats = {n: _material(n) for n in MATERIALS}
        roots = {}
        keep = unreal.AttachmentRule.KEEP_WORLD
        with unreal.ScopedSlowTask(len(spec), "Building C62 train") as task:
            task.make_dialog(True)
            for part in spec:
                task.enter_progress_frame(1)
                group = part["group"]
                if group not in roots:
                    root = actors.spawn_actor_from_class(
                        unreal.StaticMeshActor, unreal.Vector(*ORIGIN), unreal.Rotator())
                    root.set_actor_label("C62_" + group)
                    root.set_folder_path(FOLDER)
                    root.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
                    roots[group] = root
                loc, rot, scale = _transform(part)
                actor = actors.spawn_actor_from_class(unreal.StaticMeshActor, loc, rot)
                comp = actor.static_mesh_component
                comp.set_mobility(unreal.ComponentMobility.MOVABLE)
                comp.set_static_mesh(meshes[part["shape"]])
                comp.set_material(0, mats[part["mat"]])
                actor.set_actor_scale3d(scale)
                actor.set_actor_label(f"{group}_{part['name']}")
                actor.set_folder_path(f"{FOLDER}/{group}")
                actor.attach_to_actor(roots[group], "", keep, keep, keep, False)
    unreal.log(f"C62 train built: {len(spec)} parts, {train_length() / 100:.2f} m long")


if unreal is not None:
    build()
