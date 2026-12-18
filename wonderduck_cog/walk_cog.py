"""WonderDuck walking with its own policy and servo model, with the centre of gravity drawn live.

Uses Hiwonder's VelocitySimulation from wonderduck_rl (policy, BAM servo model, random 15-25 ms
servo delay) and adds only drawing and keyboard steering in the native MuJoCo viewer:
  red ball      = CoG              red line  = drop to the floor
  red disc      = CoG shadow        red trail = where the shadow has been (last ~3 s)
  green outline = support area (sole vertices of the feet touching the floor, wrapped in a hull)
Drive by HOLDING keys (window focused); let go and it stops and stands still:
       Up / Down  forward / back    Left / Right  turn    , / .  side-step left / right
       Shift  full speed            End  reset            Space  pause

Run from the repo root with the Python 3.12 env (see README.md):
  wonderduck_rl/.venv/Scripts/python.exe wonderduck_cog/walk_cog.py [policy.onnx] [--snapshot out.png]
"""
import sys, time, collections
import numpy as np
import mujoco, mujoco.viewer
from pathlib import Path

WONDERDUCK_RL = Path(__file__).resolve().parents[1] / "wonderduck_rl"
sys.path.insert(0, str(WONDERDUCK_RL / "src"))
DEFAULT_POLICY = WONDERDUCK_RL / "src/mjlab_microduck/wonderduck/teachers/walking.onnx"
from mjlab_microduck.wonderduck.infer_velocity import parse_args, VelocitySimulation, PHYSICS_DT, CONTROL_DT

policy = next((a for a in sys.argv[1:] if a.endswith(".onnx")), str(DEFAULT_POLICY))
args = parse_args(["--walking", policy])
# Their player strips the coloured display meshes (its browser draws its own). They are massless
# and collision-free (density 0, contype 0), so keeping them for this viewer leaves physics unchanged.
# Those display meshes are very detailed (~2.9 M triangles), which made the viewer lag, so the viewer
# gets simplified copies (cached in .mesh_cache/). Collision meshes, and so the physics, are untouched.
KEEP_LOOKS = "--collision-look" not in sys.argv
DISPLAY_FACES = 8000  # triangles per display mesh after simplification
CACHE = Path(__file__).resolve().parent / ".mesh_cache"


def is_display(geom):
    return (geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.group == 2
            and geom.contype == 0 and geom.conaffinity == 0 and geom.density == 0)


def simplified(source):
    """Path of a cached copy of `source` reduced to about DISPLAY_FACES triangles."""
    out = CACHE / ("%s_%d_fqmr.obj" % (source.stem, DISPLAY_FACES))
    if not out.exists():
        import trimesh, pyfqmr
        mesh = trimesh.load(source, force="mesh", process=True)
        if len(mesh.faces) > DISPLAY_FACES:
            # preserve_border keeps open edges fixed; without it thin black parts tore into spikes
            simp = pyfqmr.Simplify(); simp.setMesh(mesh.vertices, mesh.faces)
            simp.simplify_mesh(target_count=DISPLAY_FACES, aggressiveness=5, preserve_border=True, verbose=False)
            v, f, _ = simp.getMesh(); mesh = trimesh.Trimesh(v, f, process=False)
        CACHE.mkdir(exist_ok=True); mesh.export(out)
    return out


def light_display_meshes(spec, xml_path):
    meshdir = (Path(xml_path).parent / spec.meshdir).resolve()
    names = {g.meshname for g in spec.geoms if is_display(g)}
    if names: print("simplifying %d display meshes (cached after the first run)..." % len(names), flush=True)
    for name in names:
        mesh = spec.mesh(name)
        mesh.file = str(simplified(meshdir / mesh.file))


def white_room(spec):
    """White sky and haze, light grey checker floor (enough contrast to see the duck move)."""
    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX: tex.rgb1 = tex.rgb2 = [1, 1, 1]
        elif tex.builtin == mujoco.mjtBuiltin.mjBUILTIN_CHECKER:
            tex.rgb1, tex.rgb2, tex.markrgb = [.82, .82, .82], [.70, .70, .70], [.55, .55, .55]
    for mat in spec.materials: mat.reflectance = 0.
    spec.visual.rgba.haze = [1, 1, 1, 1]


_delete, _from_file = mujoco.MjSpec.delete, mujoco.MjSpec.from_file
if KEEP_LOOKS: mujoco.MjSpec.delete = lambda self, element: None
def _load(path, *a, **k):
    spec = _from_file(path, *a, **k)
    if KEEP_LOOKS: light_display_meshes(spec, path)
    white_room(spec); return spec
mujoco.MjSpec.from_file = staticmethod(_load)
try: sim = VelocitySimulation(args)
finally: mujoco.MjSpec.delete, mujoco.MjSpec.from_file = _delete, _from_file
m, d = sim.model, sim.data
ROOT = sim.model.body("trunk_base").rootid[0]
RED = np.array([1, .1, .1, 1], np.float32); GREEN = np.array([.1, 1, .2, 1], np.float32)
TRAIL_EVERY = 3  # control steps between trail points (fewer segments keep rendering fast)
trail = collections.deque(maxlen=int(3 / CONTROL_DT / TRAIL_EVERY))
control_count = 0


def control():
    global control_count
    sim.control_step(); control_count += 1
    if control_count % TRAIL_EVERY == 0: trail.append(d.subtree_com[ROOT, :2].copy())
paused = False; reset = False

# Hold-to-drive. The MuJoCo viewer only reports key presses, not releases, so held keys are read
# from Windows directly, and only while this program's window has focus.
import ctypes, os
from ctypes import wintypes
user32 = ctypes.windll.user32
# Declare the types: without them ctypes truncates the 64-bit window handle and the focus check fails.
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
VK = {"up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "comma": 0xBC, "period": 0xBE, "shift": 0x10}
CRUISE = np.array([.25, .15, .8], np.float32)   # vx m/s, vy m/s, yaw rad/s while a key is held
# Shift: the policy's own limits (sim.limits = 0.4 m/s, 0.3 m/s, 1.0 rad/s)


def held(name):
    return bool(user32.GetAsyncKeyState(VK[name]) & 0x8000)


def focused():
    pid = wintypes.DWORD(); user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), ctypes.byref(pid))
    return pid.value == os.getpid()


def keyboard_command():
    """(vx, vy, yaw rate) from the keys held right now; zero (stand still) when none are."""
    if not focused(): return np.zeros(3, np.float32)
    axes = np.array([held("up") - held("down"), held("comma") - held("period"), held("left") - held("right")], np.float32)
    return axes * (sim.limits if held("shift") else CRUISE)


def on_key(code):
    global paused, reset
    if code == 32: paused = not paused  # Space
    elif code == 269: reset = True      # End


def hull(points):
    pts = sorted(set(map(tuple, np.round(points, 5))))
    if len(pts) < 3: return pts
    cross = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0: hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


FLOOR = m.geom_bodyid == 0
SOLE_MM = 2.0  # a foot vertex within this height of the floor counts as touching


def feet_in_contact():
    return {c.geom2 if FLOOR[c.geom1] else c.geom1 for c in d.contact[:d.ncon] if FLOOR[c.geom1] != FLOOR[c.geom2]}


def support_points():
    """Sole vertices (world x, y) of every foot touching the floor."""
    pts = []
    for g in feet_in_contact():
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: pts.append(d.geom_xpos[g, :2]); continue
        mesh = m.geom_dataid[g]; a, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        world = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        pts.extend(world[world[:, 2] < world[:, 2].min() + SOLE_MM / 1000, :2])
    return np.array(pts).reshape(-1, 2)


def draw(scn, keep=False):
    if not keep: scn.ngeom = 0
    def geom(kind, size, pos, rgba):
        if scn.ngeom >= scn.maxgeom: return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, kind, np.array(size, float), np.array(pos, float), np.eye(3).flatten(), rgba)
        scn.ngeom += 1; return g
    def line(a, b, rgba, width=2):
        g = geom(mujoco.mjtGeom.mjGEOM_LINE, [0, 0, 0], [0, 0, 0], rgba)
        if g is not None: mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, np.array(a, float), np.array(b, float))
    c = d.subtree_com[ROOT].copy(); shadow = np.array([c[0], c[1], .001])
    geom(mujoco.mjtGeom.mjGEOM_SPHERE, [.008, 0, 0], c, RED)
    geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [.008, .0005, 0], shadow, RED * [1, 1, 1, .6])
    line(c, shadow, RED)
    pts = list(trail)
    for a, b in zip(pts, pts[1:]): line([*a, .001], [*b, .001], RED * [1, 1, 1, .7], 3)
    poly = hull(support_points())
    for a, b in zip(poly, poly[1:] + poly[:1]): line([*a, .0015], [*b, .0015], GREEN, 3)
    return c, poly


def inside(p, poly):
    if len(poly) < 3: return False
    return all((b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= 0 for a, b in zip(poly, poly[1:] + poly[:1]))


decimation = round(CONTROL_DT / PHYSICS_DT)

if "--snapshot" in sys.argv:  # walk 3 s forward headless, save frames, print stats
    out = sys.argv[sys.argv.index("--snapshot") + 1]; sim.set_velocity((.2, 0, 0)); inside_n = total = 0; frames = []
    r = mujoco.Renderer(m, 480, 600); opt = mujoco.MjvOption()
    for i in range(int(3 / PHYSICS_DT)):
        if i % decimation == 0:
            control()
            c, poly = d.subtree_com[ROOT], hull(support_points()); total += 1; inside_n += inside(c[:2], poly)
        sim.physics_step()
        if i in (int(2.9 / PHYSICS_DT), int(3 / PHYSICS_DT) - 1) or i == int(2.95 / PHYSICS_DT):
            for az in ((150,) if len(frames) else (150, 90)):
                cam = mujoco.MjvCamera(); cam.lookat[:] = d.subtree_com[ROOT]; cam.lookat[2] = .05; cam.distance = .55; cam.azimuth = az; cam.elevation = -35
                r.update_scene(d, cam, opt); draw(r.scene, keep=True); frames.append(r.render())
    from PIL import Image; Image.fromarray(np.concatenate(frames[:2], 1)).save(out)
    print("saved", out, "| CoG shadow inside support area on %d/%d control steps" % (inside_n, total)); sys.exit()
FRAME_DT = 1 / 60   # redraw rate; never redraw per physics step (that crashed the viewer)
RUN_FOR = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else None  # auto-exit, for tests
AUTO_WALK = "--auto-walk" in sys.argv  # test: walk forward at 0.2 m/s instead of reading the keyboard


def panel(c, poly):
    vx, vy, wz = sim.velocity
    return (None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
            "CoG x\nCoG y\nCoG z\ncommand vx vy wz\nshadow in support?\nkeys",
            "%+.3f m\n%+.3f m\n%.3f m\n%+.2f %+.2f %+.2f\n%s\nhold arrows walk/turn  , . side  Shift fast  End reset"
            % (c[0], c[1], c[2], vx, vy, wz,
               ("yes" if inside(c[:2], poly) else "NO") + "  (%d feet down)" % len(feet_in_contact())))


with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as v:
    v.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 0  # solid parts; press T for see-through
    v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = sim.trunk; v.cam.distance = .7; v.cam.elevation = -20
    step = 0; start = t_begin = time.perf_counter(); sim_start = d.time; frames = 0; sim_begin = d.time
    while v.is_running():
        now = time.perf_counter()
        if RUN_FOR and now - t_begin > RUN_FOR: break
        if reset:
            sim.reset(); trail.clear(); reset = False; step = 0
            start, sim_start = now, d.time
        sim.set_velocity((.2, 0, 0) if AUTO_WALK else keyboard_command())  # their player smooths it (EMA)
        if paused:
            start, sim_start = now, d.time  # pausing must not make the sim race to catch up
        else:
            # catch the simulation up to the wall clock (at most 1/10 s per frame, so a stall can't snowball)
            for _ in range(int(.1 / PHYSICS_DT)):
                if d.time - sim_start >= now - start: break
                if step % decimation == 0: control()
                sim.physics_step(); step += 1
            else:
                start, sim_start = now, d.time  # fell behind: drop the backlog instead of fast-forwarding
        with v.lock():
            c, poly = draw(v.user_scn)
        v.set_texts(panel(c, poly))
        v.sync(); frames += 1
        time.sleep(max(0, FRAME_DT - (time.perf_counter() - now)))
    if RUN_FOR:
        wall = time.perf_counter() - t_begin
        print("ran %.1f s wall, %.1f s sim (%.0f%% of real time), %.0f frames/s, CoG x %+.3f y %+.3f m"
              % (wall, d.time - sim_begin, 100 * (d.time - sim_begin) / wall, frames / wall, *d.subtree_com[ROOT, :2]), flush=True)
