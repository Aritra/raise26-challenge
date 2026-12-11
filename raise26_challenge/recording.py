"""Session recording: 2x2 split view of the four corner cameras (SplitRecorder), or six tiles with
the bird's-eye feed and a 3D planning view (SixTileRecorder)."""
from __future__ import annotations

import cv2
import mujoco
import numpy as np

from raise26_challenge import lens as L
from raise26_challenge import scene as S


class SplitRecorder:
    """Renders the corner cameras into one 2x2 frame (tile w x h each) under a time header.

    Layout:  far_left  | far_right
             near_left | near_right
    """

    def __init__(self, model: mujoco.MjModel, tile_w: int = 640, tile_h: int = 480,
                 cameras=S.CORNER_CAMERAS, fps: int = 20, title: str = ""):
        self.model, self.cameras, self.fps, self.title = model, cameras, fps, title
        self.tile = (tile_w, tile_h)
        self.feeds = L.FeedRenderer(model)        # camera tiles show the real (distorted) feeds
        self.frames: list[np.ndarray] = []
        self.every = max(1, round(1.0 / (fps * model.opt.timestep)))
        self._steps = 0

    def render(self, data: mujoco.MjData) -> np.ndarray:
        tiles = []
        for cam in self.cameras:
            img = self._cam_tile(data, cam)
            cv2.putText(img, cam, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
        header = np.zeros((36, grid.shape[1], 3), np.uint8)
        text = f"{self.title}   t = {data.time:7.2f} s" if self.title else f"t = {data.time:7.2f} s"
        cv2.putText(header, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        return np.vstack([header, grid])

    def _cam_tile(self, data: mujoco.MjData, cam: str) -> np.ndarray:
        img = self.feeds.feed(data, cam)
        if (img.shape[1], img.shape[0]) != self.tile:
            img = cv2.resize(img, self.tile, interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img)

    def on_step(self, data: mujoco.MjData) -> None:
        """Call after every physics step; records at `fps`."""
        self._steps += 1
        if self._steps % self.every == 0:
            self.frames.append(self.render(data))

    def save(self, path) -> None:
        import mediapy
        mediapy.write_video(str(path), self.frames, fps=self.fps)


class SixTileRecorder(SplitRecorder):
    """3x2 frame: the four corner cameras, the bird's-eye feed and a 3D planning view.

    Layout:  far_left  | far_right  | bird's-eye
             near_left | near_right | planning view

    Planning view (no robot, no cubes): a camera circling the table centre; the kit's vision
    height map as semi-transparent boxes, the current cube's planned transfer path, and a red
    ball on the path at the point nearest the gripper (it moves source -> destination with the
    gripper). `source`: the KitPipeline (reads .height_map and .task['path']); without one, or
    before the first plan, the view shows the bare scene.
    """

    MAP_BLOCK = 2           # height-map cells merged per box side
    ORBIT_DEG_S = 12.0      # camera azimuth rate

    def __init__(self, model: mujoco.MjModel, source=None, tile_w: int = 480, tile_h: int = 360,
                 fps: int = 20, title: str = ""):
        super().__init__(model, tile_w, tile_h, S.CORNER_CAMERAS, fps, title)
        self.source = source
        self.view = mujoco.Renderer(model, tile_h, tile_w, max_geom=20000)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = (0.40, 0.0, 0.08)
        self.cam.distance, self.cam.elevation = 1.45, -38.0
        robot_bodies = {model.body(n).id for n in ("hand", "left_finger", "right_finger")} | {
            i for i in range(model.nbody) if model.body(i).name.startswith("link")}
        cube_bodies = {model.body(n).id for n in S.CUBE_NAMES}
        rig = {i for i in range(model.nbody) if model.body(i).name.endswith("_mount")}
        self.hidden = {g for g in range(model.ngeom)
                       if model.geom_bodyid[g] in robot_bodies | cube_bodies | rig
                       or (model.geom(g).name or "").endswith(("_post", "_bracket"))}
        self.site = model.site("gripper").id if "gripper" in [model.site(i).name for i in range(model.nsite)] else None
        self._boxes = (None, [])

    def _map_boxes(self, hm):
        """(centre, half-size) of merged height-map boxes; cached per map."""
        if self._boxes[0] is hm:
            return self._boxes[1]
        b = self.MAP_BLOCK
        nx, ny = hm.h.shape[0] // b * b, hm.h.shape[1] // b * b
        h = hm.h[:nx, :ny].reshape(nx // b, b, ny // b, b).max(axis=(1, 3))
        out = []
        for i, j in zip(*np.nonzero(h > 0.005)):
            c = (hm.x0 + (i + 0.5) * b * hm.cell, hm.y0 + (j + 0.5) * b * hm.cell, h[i, j] / 2)
            out.append((np.array(c), np.array([b * hm.cell / 2, b * hm.cell / 2, h[i, j] / 2])))
        self._boxes = (hm, out)
        return out

    def _add(self, scn, gtype, size, pos, rgba, mat=None, frm=None, to=None):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                            np.eye(3).ravel() if mat is None else mat, np.asarray(rgba, np.float32))
        if frm is not None:
            mujoco.mjv_connector(g, gtype, size[0], np.asarray(frm, float), np.asarray(to, float))
        scn.ngeom += 1

    def render_planning(self, data: mujoco.MjData) -> np.ndarray:
        self.cam.azimuth = 135.0 + self.ORBIT_DEG_S * data.time
        self.view.update_scene(data, camera=self.cam)
        scn = self.view.scene
        scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0     # the hidden robot casts no shadow
        for k in range(scn.ngeom):
            g = scn.geoms[k]
            if g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and g.objid in self.hidden:
                g.rgba[3] = 0.0
        hm = getattr(self.source, "height_map", None)
        task = getattr(self.source, "task", None) or {}
        path = task.get("path")
        if hm is not None:
            for c, hs in self._map_boxes(hm):
                self._add(scn, mujoco.mjtGeom.mjGEOM_BOX, hs, c, (1.0, 0.85, 0.2, 0.25))
        if path is not None:
            p = path.points
            for a, b in zip(p[:-1:2], p[2::2]):
                self._add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, (0.007, 0, 0), a, (0.0, 0.9, 1.0, 1.0), frm=a, to=b)
            hand = data.site_xpos[self.site] if self.site is not None else p[0]
            k = int(np.argmin(np.linalg.norm(p - hand, axis=1)))
            self._add(scn, mujoco.mjtGeom.mjGEOM_SPHERE, (0.025, 0, 0), p[k], (1.0, 0.05, 0.05, 1.0))
        img = np.ascontiguousarray(self.view.render())
        cv2.putText(img, "planning view (vision map, path)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return img

    def render(self, data: mujoco.MjData) -> np.ndarray:
        tiles = []
        for cam in self.cameras:
            img = self._cam_tile(data, cam)
            cv2.putText(img, cam, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        bev = self._cam_tile(data, "birdseye")
        cv2.putText(bev, "birdseye", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        grid = np.vstack([np.hstack(tiles[:2] + [bev]), np.hstack(tiles[2:4] + [self.render_planning(data)])])
        header = np.zeros((36, grid.shape[1], 3), np.uint8)
        text = f"{self.title}   t = {data.time:7.2f} s" if self.title else f"t = {data.time:7.2f} s"
        cv2.putText(header, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        return np.vstack([header, grid])
