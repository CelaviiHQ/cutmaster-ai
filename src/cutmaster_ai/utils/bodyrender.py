"""Render a fitted 3D body into passes (rotomation slice 2): digital double, shadow, holdout.

moderngl (MIT) on a headless OpenGL 3.3 core context: Apple's own GL on macOS (arm64 wheels exist),
EGL or the system driver elsewhere. No window, no pyglet, no pyrender. Chosen over pyrender because
pyrender's offscreen mode needs EGL or OSMesa, which macOS lacks, and over a pure numpy rasteriser
because a body is 37 000 triangles and a frame is a few milliseconds here.

The camera is the fit's own pinhole camera (``focal``, centre of the frame), in the model's camera
system (OpenCV: x right, y down, z forward). Passes, all at the source's pixel size:

* **double**: the mesh in flat grey with a headlight and a key light, straight alpha (RGBA).
* **holdout**: the same silhouette as a matte (alpha only), anti-aliased by 4x multisampling.
* **shadow**: the mesh projected along the light onto the ground plane, drawn as black with alpha. The
  light is sampled over a small disc, so the shadow is hard where the body touches the ground and
  softens with height (contact hardening), which is what sells a contact shadow.

Nothing here imports torch; a context is created on first use and ``close`` releases it.
"""

from __future__ import annotations

from ..errors import ResolveError
from .lazy_numpy import np

__all__ = ["BodyRenderer", "RenderUnavailable", "available"]

SAMPLES = 4  # multisampling for the edges of the double and the holdout
SHADOW_TAPS = 12  # light samples over the disc; more is smoother and slower
LIGHT_RADIUS = 0.07  # the lamp's angular radius (tan); ~4 degrees, a bright overcast sun
NEAR, FAR = 0.05, 500.0

_VERT = """
#version 330
uniform mat4 proj;
in vec3 pos;
in vec3 nrm;
out vec3 v_n;
out vec3 v_p;
void main() {
    v_p = pos;
    v_n = nrm;
    gl_Position = proj * vec4(pos, 1.0);
}
"""
_FRAG_DOUBLE = """
#version 330
uniform vec3 base;
uniform vec3 key_dir;   // direction light travels
in vec3 v_n;
in vec3 v_p;
out vec4 colour;
void main() {
    vec3 n = normalize(v_n);
    vec3 v = normalize(-v_p);
    if (dot(n, v) < 0.0) n = -n;
    float head = max(dot(n, v), 0.0);
    float key = max(dot(n, -key_dir), 0.0);
    float lum = 0.18 + 0.42 * head + 0.40 * key;
    colour = vec4(base * lum, 1.0);
}
"""
_FRAG_FLAT = """
#version 330
uniform float value;
out vec4 colour;
void main() { colour = vec4(value, value, value, value); }
"""


class RenderUnavailable(ResolveError):
    """moderngl is missing or this machine cannot make an OpenGL 3.3 context."""

    code = "RENDER_UNAVAILABLE"
    category = "not_applied"
    remediation = (
        "Install the optional extra: pip install 'cutmaster-ai[body3d]' (moderngl needs an OpenGL "
        "3.3 driver; macOS and Windows have one, a Linux box needs Mesa or a GPU driver)."
    )


def available() -> bool:
    """True when moderngl imports (the context itself is only made on first render)."""
    import importlib.util

    return importlib.util.find_spec("moderngl") is not None


def _projection(width: int, height: int, focal: float, cx: float, cy: float):
    """Clip-space matrix of an OpenCV pinhole camera (row-major numpy; sent transposed)."""
    a = (FAR + NEAR) / (FAR - NEAR)
    b = -2.0 * FAR * NEAR / (FAR - NEAR)
    m = np.zeros((4, 4), np.float32)
    m[0, 0] = 2.0 * focal / width
    m[0, 2] = 2.0 * cx / width - 1.0
    m[1, 1] = -2.0 * focal / height
    m[1, 2] = 1.0 - 2.0 * cy / height
    m[2, 2] = a
    m[2, 3] = b
    m[3, 2] = 1.0
    return m


def vertex_normals(verts, faces):
    """Area-weighted vertex normals, ``(V, 3)`` float32."""
    v = np.asarray(verts, np.float32)
    f = np.asarray(faces, np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(length, 1e-12)).astype(np.float32)


class BodyRenderer:
    """One GL context, one size. ``double`` and ``shadow`` take camera-space vertices in metres."""

    def __init__(self, width: int, height: int, faces):
        try:
            import moderngl
        except ImportError as exc:
            raise RenderUnavailable("moderngl is not installed") from exc
        self._gl = moderngl
        try:
            self.ctx = moderngl.create_standalone_context(require=330)
        except Exception as exc:  # noqa: BLE001 - any driver failure is "cannot render here"
            raise RenderUnavailable(f"no OpenGL 3.3 context: {exc}") from exc
        self.width, self.height = int(width), int(height)
        try:
            self.faces = np.ascontiguousarray(faces, np.uint32)
            self._ibo = self.ctx.buffer(self.faces.tobytes())
            self._prog_double = self.ctx.program(vertex_shader=_VERT, fragment_shader=_FRAG_DOUBLE)
            self._prog_flat = self.ctx.program(vertex_shader=_VERT, fragment_shader=_FRAG_FLAT)
            size = (self.width, self.height)
            self._ms = self.ctx.framebuffer(
                [self.ctx.renderbuffer(size, 4, samples=SAMPLES)],
                self.ctx.depth_renderbuffer(size, samples=SAMPLES),
            )
            self._rs = self.ctx.framebuffer(
                [self.ctx.renderbuffer(size, 4)], self.ctx.depth_renderbuffer(size)
            )
            self._buf_pos = self.ctx.buffer(reserve=4)
            self._buf_nrm = self.ctx.buffer(reserve=4)
        except Exception:
            self.ctx.release()  # a half-built renderer must not keep the GL context alive
            raise

    # -- plumbing ---------------------------------------------------------

    def close(self) -> None:
        self.ctx.release()

    def _draw(self, prog, verts, with_normals: bool) -> None:
        """Draw the mesh and release the vertex array (one is made per draw: the buffers change)."""
        vao = self._vao(prog, verts, with_normals)
        try:
            vao.render()
        finally:
            vao.release()

    def _vao(self, prog, verts, with_normals: bool):
        pos = np.ascontiguousarray(verts, np.float32)
        self._buf_pos.orphan(pos.nbytes)
        self._buf_pos.write(pos.tobytes())
        content = [(self._buf_pos, "3f", "pos")]
        if with_normals:
            nrm = vertex_normals(pos, self.faces)
            self._buf_nrm.orphan(nrm.nbytes)
            self._buf_nrm.write(nrm.tobytes())
            content.append((self._buf_nrm, "3f", "nrm"))
        elif "nrm" in prog:
            content.append((self._buf_pos, "3f", "nrm"))  # unused by the flat program
        return self.ctx.vertex_array(prog, content, self._ibo)

    def _proj(self, prog, focal, centre):
        cx, cy = centre if centre is not None else (self.width / 2.0, self.height / 2.0)
        m = _projection(self.width, self.height, focal, cx, cy)
        prog["proj"].write(m.T.copy().tobytes())

    def _read_ms(self) -> object:
        self.ctx.copy_framebuffer(self._rs, self._ms)
        raw = self._rs.read(components=4)
        img = np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 4)
        return img[::-1]  # GL rows start at the bottom

    # -- passes ------------------------------------------------------------

    def double(
        self,
        verts,
        focal: float,
        centre=None,
        *,
        colour=(0.62, 0.62, 0.64),
        key_dir=(-0.35, 0.8, 0.5),
    ):
        """``(rgba, silhouette)``: the grey double as straight-alpha RGBA uint8, and its alpha as a
        matte (uint8). Pixels outside the body are zero."""
        ctx = self.ctx
        ctx.enable(self._gl.DEPTH_TEST)
        ctx.disable(self._gl.BLEND)
        ctx.disable(self._gl.CULL_FACE)
        self._ms.use()
        self._ms.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        prog = self._prog_double
        self._proj(prog, focal, centre)
        prog["base"].value = tuple(float(c) for c in colour)
        k = np.asarray(key_dir, np.float32)
        prog["key_dir"].value = tuple(float(c) for c in (k / np.linalg.norm(k)))
        self._draw(prog, verts, True)
        img = self._read_ms().astype(np.float32)
        alpha = img[..., 3:4]
        rgb = np.where(alpha > 0, img[..., :3] * (255.0 / np.maximum(alpha, 1.0)), 0.0)
        out = np.concatenate([np.clip(rgb, 0, 255), alpha], axis=-1).astype(np.uint8)
        return out, out[..., 3].copy()

    def silhouette(self, verts, focal: float, centre=None):
        """The holdout matte alone (uint8), without shading."""
        ctx = self.ctx
        ctx.enable(self._gl.DEPTH_TEST)
        ctx.disable(self._gl.BLEND)
        ctx.disable(self._gl.CULL_FACE)
        self._ms.use()
        self._ms.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        prog = self._prog_flat
        self._proj(prog, focal, centre)
        prog["value"].value = 1.0
        self._draw(prog, verts, False)
        return self._read_ms()[..., 3].copy()

    def shadow(
        self,
        verts,
        focal: float,
        plane_up,
        plane_d: float,
        light_dir,
        centre=None,
        *,
        opacity: float = 0.6,
        taps: int = SHADOW_TAPS,
        radius: float = LIGHT_RADIUS,
    ):
        """The body's shadow on the ground plane as a matte (uint8, 0 = none, ``255 * opacity`` at
        most). ``plane_up`` is the unit normal pointing up and ``plane_d`` satisfies ``up . p = d`` on
        the plane (``bodyfit.fit_ground``); ``light_dir`` is the direction light travels."""
        ctx = self.ctx
        ctx.disable(self._gl.DEPTH_TEST)
        ctx.disable(self._gl.BLEND)
        ctx.disable(self._gl.CULL_FACE)
        up = np.asarray(plane_up, np.float64)
        up = up / np.linalg.norm(up)
        light = np.asarray(light_dir, np.float64)
        light = light / np.linalg.norm(light)
        if light @ up > -0.05:
            return np.zeros(
                (self.height, self.width), np.uint8
            )  # a lamp below the horizon: no shadow
        # an orthonormal basis across the light to spread the taps over the lamp's disc
        a = np.cross(light, [0.0, 0.0, 1.0])
        if np.linalg.norm(a) < 1e-3:
            a = np.cross(light, [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(light, a)
        golden = np.pi * (3.0 - np.sqrt(5.0))
        acc = np.zeros((self.height, self.width), np.float32)
        v = np.asarray(verts, np.float64)
        self._rs.use()
        prog = self._prog_flat
        self._proj(prog, focal, centre)
        prog["value"].value = 1.0
        for i in range(max(1, taps)):
            r = radius * np.sqrt((i + 0.5) / taps) if taps > 1 else 0.0
            th = i * golden
            ldir = light + r * (np.cos(th) * a + np.sin(th) * b)
            ldir /= np.linalg.norm(ldir)
            # project each vertex along ldir onto up . p = d
            t = ((up @ v.T) - plane_d) / (up @ ldir)
            proj = (v - t[:, None] * ldir[None, :]).astype(np.float32)
            self._rs.clear(0.0, 0.0, 0.0, 0.0)
            self._draw(prog, proj, False)
            acc += np.frombuffer(self._rs.read(components=4), np.uint8).reshape(
                self.height, self.width, 4
            )[::-1, :, 3]
        return np.clip(acc / max(1, taps) * opacity, 0, 255).astype(np.uint8)
