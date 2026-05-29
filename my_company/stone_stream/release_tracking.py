# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary

import asyncio
import carb
import glob
import json
import math
import os
import random

import omni.ext
import omni.usd
import omni.replicator.core as rep
from pxr import UsdGeom, UsdLux, Gf, Usd, Sdf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Scale factor: USD units per real-world meter
# Derived from stone placement range (~822 units ≈ 4m lateral playing width)
SCALE_USD_PER_METER = 200.0

# Physics parameter ranges (SI units)
INITIAL_SPEED_MIN = 1.5   # m/s along sheet (real range ~1.5-5.0)
INITIAL_SPEED_MAX = 5.0
ANGULAR_VEL_MIN = 0.5     # rad/s handle spin
ANGULAR_VEL_MAX = 3.5
SIMULATION_FPS = 30
SIMULATION_DT = 1.0 / SIMULATION_FPS
SPEED_STOP_THRESHOLD = 0.01  # m/s — below this the stone is considered stopped

# Pebble-friction model constants (derived from shotSim.py)
ROCK_MASS = 19.96            # kg
ROCK_OUTER_RADIUS = 0.1525   # m
ROCK_BAND_RADIUS = 0.065     # m (running-band contact radius)
ROCK_INERTIA = 0.5 * ROCK_MASS * ROCK_OUTER_RADIUS ** 2
GRAVITY = 9.81
NUM_PEBBLES = 120            # contact points around running band
PEBBLE_DELTA = 2.0 * math.pi / NUM_PEBBLES
F_PER_PEBBLE = ROCK_MASS * GRAVITY / NUM_PEBBLES  # weight per contact point
# Friction coefficient range: μ_base * √v  (shotSim default 0.008)
BASE_MU_MIN = 0.005          # slippery / well-pebbled ice
BASE_MU_MAX = 0.012          # heavy / frosty ice
# Front/rear asymmetry factor A (shotSim default 10)
FRONT_REAR_RATIO_MIN = 5.0
FRONT_REAR_RATIO_MAX = 15.0
# Lateral curl force multiplier (shotSim uses 5× on F_x)
CURL_FORCE_MULTIPLIER = 5.0

# Stone oriented bounding box half-extents in USD units
# Approximate: radius 14 in X/Y, half-height ~7 in Z
STONE_HALF_EXTENTS = (14.0, 14.0, 7.0)

# Camera preset constants
CAMERA_OVERHEAD = "Overhead"
CAMERA_SIDE_BROADCAST = "Side Broadcast"
CAMERA_RELEASE_ZOOM = "Release Zoom"
CAMERA_MULTI_VIEW = "Multi-View"
CAMERA_PRESETS = [CAMERA_RELEASE_ZOOM, CAMERA_OVERHEAD, CAMERA_SIDE_BROADCAST, CAMERA_MULTI_VIEW]


# Coordinate origin (imported from extension but duplicated here for independence)
USD_ORIGIN_X = 1747.89742
USD_ORIGIN_Y = 0.0
USD_ORIGIN_Z = 36.5

# Stone leaves the playing area (house end)
SHEET_END_X = USD_ORIGIN_X - 640

# Hog line prim path (used to compute delivery start at runtime)
HOG_LINE_PRIM_PATH = "/World/hd_rings/hog_line/fp_logo_plane"
# House rings prim path (camera is fixed above the house center)
HOUSE_RINGS_PRIM_PATH = "/World/hd_rings/gsoc_rings/fp_logo_plane"

# How far before the hog line (in meters) the stone appears for data capture
PRE_HOG_BUFFER_METERS = 2.0
# How far past the hog line (in meters) we continue capturing before ending
POST_HOG_BUFFER_METERS = 3.0
# Minimum distance past the hog line (in meters) a shot must reach to be valid.
MIN_POST_HOG_METERS = 3.0

# Hidden position for non-active stones
HIDDEN_STONE_POS = (99999.0, 99999.0, -99999.0)

# Curler follower (delivering player) trailing the released stone.
# The curler2 prim's pivot is near the figure's head, so the visible body
# extends roughly +0.8m in USD-X (downward in frame) from the pivot.  These
# offsets place the *pivot* — tune until the visible figure lines up.
CURLER2_PRIM_PATH = "/World/curler2"
CURLER2_BASE_TRAIL_METERS = 0.15   # pivot relative to stone in USD +X (negative = pivot ahead of stone)
CURLER2_LATERAL_OFFSET_METERS = -0.1  # USD +Y offset to compensate for off-center geometry
CURLER2_PER_SHOT_JITTER_METERS = 0.075  # ±0.075m per shot (0.15m total spread)
CURLER2_POST_HOG_GROWTH_PER_METER = 0.35  # additional separation per meter pcommit and ast the hog line
# NOTE: the curler2 prim's rotation and resting Z height are authored correctly
# in the base arena USD (figure at x,y (0,0), correct orientation).  The
# extension only slides the figure in X/Y to trail the stone and applies a
# uniform size boost (below).  Earlier attempts to author correction *rotations*
# pivoted around the enclosing xform's center and dragged the figure off
# position; leaving the authored rotation alone avoids that entirely.
#
# Uniform size multiplier applied on top of the authored scale.  Implemented as
# a dedicated, innermost scale op so it grows only the geometry — never the
# trailing translation — and is set absolutely so it never compounds across
# hot-reloads.  Set to 1.0 to use the authored scale unchanged.
CURLER2_SIZE_MULTIPLIER = 1.75

# Class IDs (matching existing extension)
CLASS_RED = 0
CLASS_YELLOW = 1

# Starting position lateral range (USD units, centered on USD_ORIGIN_Y)
START_Y_RANGE = 80.0  # ±80 units = ±0.4m across the sheet

# Per-frame camera jitter ranges (simulate handheld / broadcast camera shake)
CAM_JITTER_XY = 0.6     # USD units positional jitter per frame (reduced for stable tracking)
CAM_JITTER_Z = 1.5      # USD units vertical jitter per frame
CAM_JITTER_FOCAL = 0.3  # mm focal length jitter per frame

# Per-sequence camera zoom range (focal length multiplier applied on top of base)
# Wide range to produce both close-up and wide shots (stones 15-80px)
CAM_ZOOM_MIN = 0.35
CAM_ZOOM_MAX = 0.90

# Release Zoom preset: moderately tighter focal length for tracking shots
# Camera stays overhead; focal lengths slightly longer than the wide default
RELEASE_ZOOM_FOCAL_MIN = 22.0   # mm (moderate wide)
RELEASE_ZOOM_FOCAL_MAX = 55.0   # mm (normal)

DEBUG_LOGGING = False


# ---------------------------------------------------------------------------
# CurlingPhysics — pebble-friction model (from shotSim.py)
# ---------------------------------------------------------------------------

class CurlingPhysics:
    """Pebble-friction curling stone simulation.

    Based on the per-pebble contact-point model from shotSim.py:
    - Friction coefficient μ ∝ √v (velocity-dependent)
    - Front/rear asymmetry (factor A) creates lateral curl from rotation
    - Torque from asymmetric friction decays angular velocity over time
    """

    def __init__(self):
        self.initial_speed = 0.0
        self.angular_velocity = 0.0
        self.base_mu = 0.008
        self.front_rear_ratio = 10.0
        self.handle_dir = 1  # +1 CW, -1 CCW

    def randomize_shot(self, seq_idx=0, total_sequences=1):
        """Randomize all physics parameters for a new shot.

        Uses stratified sampling when total_sequences > 1 so the full
        speed range is covered evenly across a large run.
        """
        if total_sequences > 1:
            bin_width = (INITIAL_SPEED_MAX - INITIAL_SPEED_MIN) / total_sequences
            bin_start = INITIAL_SPEED_MIN + bin_width * seq_idx
            self.initial_speed = random.uniform(bin_start, bin_start + bin_width)
        else:
            self.initial_speed = random.uniform(INITIAL_SPEED_MIN, INITIAL_SPEED_MAX)

        self.base_mu = random.uniform(BASE_MU_MIN, BASE_MU_MAX)
        self.front_rear_ratio = random.uniform(FRONT_REAR_RATIO_MIN, FRONT_REAR_RATIO_MAX)
        self.handle_dir = random.choice([-1, 1])
        self.angular_velocity = self.handle_dir * random.uniform(ANGULAR_VEL_MIN, ANGULAR_VEL_MAX)

    def initial_state(self, start_x, start_y, start_z):
        """Create the initial state tuple for the stone at the delivery point.

        State: (x, y, z, vx, vy, vz, angle, omega)
        - x, y, z: USD world coordinates
        - vx, vy, vz: velocity in m/s (SI)
        - angle: cumulative rotation in radians
        - omega: angular velocity in rad/s
        """
        return (
            start_x, start_y, start_z,
            -self.initial_speed,  # travelling -X (toward house)
            0.0,                  # lateral velocity starts at zero; curl develops from friction
            0.0,                  # no vertical velocity
            0.0,                  # initial angle
            self.angular_velocity,
        )

    def step(self, state):
        """Advance one simulation frame using constant velocity + angular velocity.

        Simple kinematic propagation: the stone continues at its current
        velocity and spin without friction losses. This ensures all shots
        travel the full capture distance regardless of initial speed.

        Returns new state tuple. The generation loop handles the end-of-sequence
        cutoff via _delivery_end_x, so no boundary check is needed here.
        """
        x, y, z, vx, vy, vz, angle, omega = state

        # Position update (convert m/s → USD units)
        x += vx * SIMULATION_DT * SCALE_USD_PER_METER
        y += vy * SIMULATION_DT * SCALE_USD_PER_METER

        # Rotation update
        angle += omega * SIMULATION_DT

        return (x, y, z, vx, vy, vz, angle, omega)


# ---------------------------------------------------------------------------
# ReleaseTrackingGenerator
# ---------------------------------------------------------------------------

class ReleaseTrackingGenerator:
    """Generates synthetic curling stone release sequences with 3D OBB labels."""

    def __init__(self, ext, num_sequences, frames_per_seq, camera_preset,
                 render_width, render_height, overwrite=True):
        """
        Args:
            ext: Reference to the stoneUpdateExtension instance.
            num_sequences: Number of shot sequences to generate.
            frames_per_seq: Maximum frames per sequence.
            camera_preset: One of CAMERA_PRESETS.
            render_width: Render resolution width.
            render_height: Render resolution height.
            overwrite: If True, overwrite existing output. If False, resume.
        """
        self._ext = ext
        self._num_sequences = num_sequences
        self._overwrite = overwrite
        self._frames_per_seq = frames_per_seq
        self._camera_preset = camera_preset
        self._render_width = render_width
        self._render_height = render_height
        self._physics = CurlingPhysics()
        self._output_dir = ""
        self._manifest_sequences = []
        self._seq_zoom_factor = 1.0
        self._seq_base_focal = 35.0
        self._render_products = {}
        self._active_writers = []
        self._house_center_x = USD_ORIGIN_X - 400  # default until computed
        self._house_center_y = USD_ORIGIN_Y
        self._overhead_cam_pos = Gf.Vec3d(self._house_center_x, USD_ORIGIN_Y, USD_ORIGIN_Z + 900)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def generate(self):
        """Run the full release tracking generation pipeline."""
        stage = omni.usd.get_context().get_stage()
        if not stage:
            carb.log_error("No USD stage found.")
            return

        # Output directory
        self._output_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "_output_release_tracking")
        )
        os.makedirs(self._output_dir, exist_ok=True)

        # Ensure stone validation has been performed
        if not hasattr(self._ext, '_controllable_stones') or not self._ext._controllable_stones:
            self._ext._controllable_stones = self._ext._validate_stones(stage)
            self._ext._apply_subdivision_to_stones(stage)

        if not self._ext._controllable_stones:
            carb.log_error("No controllable stones found. Cannot generate.")
            return

        # Compute delivery start X from the hog line position
        self._delivery_start_x = self._compute_delivery_start_x(stage)
        if self._delivery_start_x is None:
            carb.log_error("Could not determine hog line position. Cannot generate.")
            return

        # Cache each stone's base orient so Z-rotation is composed on top
        self._base_orient = {}
        for prim in self._ext._controllable_stones:
            xform = UsdGeom.Xformable(prim)
            for op in xform.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                    q = op.Get()
                    # Ensure Quatf for consistency with xformOp type
                    if isinstance(q, Gf.Quatd):
                        q = Gf.Quatf(q.GetReal(), Gf.Vec3f(*q.GetImaginary()))
                    self._base_orient[prim.GetPath()] = q
                    break

        rt_subframes = 8

        # Handle resume: find existing completed sequences
        start_seq_idx = 0
        self._manifest_sequences = []
        if not self._overwrite and os.path.exists(self._output_dir):
            for d in sorted(os.listdir(self._output_dir)):
                if not d.startswith("shot_"):
                    continue
                seq_dir = os.path.join(self._output_dir, d)
                seq_json = os.path.join(seq_dir, "sequence.json")
                if os.path.isdir(seq_dir) and os.path.exists(seq_json):
                    try:
                        with open(seq_json, 'r') as f_json:
                            seq_data = json.load(f_json)
                        self._manifest_sequences.append({
                            "id": d,
                            "num_frames": seq_data.get("metadata", {}).get("num_frames", 0),
                            "stone_color": seq_data.get("metadata", {}).get("stone_color", "unknown"),
                        })
                    except (json.JSONDecodeError, KeyError):
                        pass
            start_seq_idx = len(self._manifest_sequences)
            if start_seq_idx > 0:
                print(f"Resuming: found {start_seq_idx} existing sequences, "
                      f"starting from shot_{start_seq_idx:05d}")

        print(f"Release Tracking: generating {self._num_sequences} sequences "
              f"(IDs {start_seq_idx}-{start_seq_idx + self._num_sequences - 1}), "
              f"max {self._frames_per_seq} frames each, camera={self._camera_preset}")

        # Determine which cameras to use (constant for the entire run)
        camera_names = self._get_camera_names()

        # Create cameras and render products ONCE — never tear down between sequences
        await self._setup_render_graph(stage, camera_names)

        for local_idx in range(self._num_sequences):
            if not self._ext._is_running:
                break

            seq_idx = start_seq_idx + local_idx
            seq_id = f"shot_{seq_idx:05d}"
            print(f"\n--- Sequence {local_idx + 1}/{self._num_sequences}: {seq_id} ---")

            # Pick a random stone and set up sequence directories
            active_stone, stone_color = self._init_sequence(stage, seq_idx)
            if active_stone is None:
                continue

            # Attach writers for this sequence's output directories
            self._attach_writers(seq_id, camera_names)

            # Randomize physics (constant-velocity model always reaches target)
            self._physics.randomize_shot(local_idx, self._num_sequences)
            start_y = USD_ORIGIN_Y + random.uniform(-START_Y_RANGE, START_Y_RANGE)
            start_x_jitter = random.uniform(-0.5, 0.5) * SCALE_USD_PER_METER

            # Per-shot curler2 trail distance: 0.2m ±0.075m (0.15m spread per release)
            self._curler2_trail_meters = CURLER2_BASE_TRAIL_METERS + random.uniform(
                -CURLER2_PER_SHOT_JITTER_METERS, CURLER2_PER_SHOT_JITTER_METERS
            )

            # Randomize lighting and camera intrinsics once per sequence
            self._ext._randomize_lighting(stage)
            # Per-sequence zoom factor — bias toward wide shots (small stones)
            # Use a Beta(2,5) distribution shifted to [CAM_ZOOM_MIN, CAM_ZOOM_MAX]
            # so ~60% of samples fall in the lower (wider) half of the range
            beta_sample = random.betavariate(2.0, 5.0)
            self._seq_zoom_factor = CAM_ZOOM_MIN + beta_sample * (CAM_ZOOM_MAX - CAM_ZOOM_MIN)
            if self._camera_camera_prims:
                for cam_name, cam_prim in self._camera_camera_prims.items():
                    self._randomize_camera_intrinsics_mild(cam_prim, cam_name)

            await omni.kit.app.get_app().next_update_async()

            # Per-shot focal point X offset (±1.5 meters for wider tracking variety)
            self._focal_x_offset = random.uniform(-1.5, 1.5) * SCALE_USD_PER_METER

            # Initial state using the validated start position
            state = self._physics.initial_state(
                self._delivery_start_x + start_x_jitter, start_y, USD_ORIGIN_Z
            )

            # Warm-up: prime the render pipeline for this sequence
            self._apply_stone_state(active_stone, state)
            self._apply_camera_tracking(state)
            await omni.kit.app.get_app().next_update_async()
            await rep.orchestrator.step_async(rt_subframes=rt_subframes)
            await omni.kit.app.get_app().next_update_async()

            # Detect warm-up images per camera
            known_images = {}
            for cam_name in camera_names:
                img_dir = self._get_image_dir(seq_id, cam_name)
                known_images[cam_name] = set(
                    os.path.basename(f) for f in glob.glob(os.path.join(img_dir, "rgb_*.png"))
                )

            # Generation loop with pending_label pattern
            frames_data = []
            pending_label = None

            for frame_idx in range(self._frames_per_seq):
                if not self._ext._is_running:
                    break

                if state is None:
                    break  # stone stopped

                # Apply current state to scene
                self._apply_stone_state(active_stone, state)
                self._apply_camera_tracking(state)
                self._apply_per_frame_camera_jitter(state)

                # Small lighting jitter (arena flicker)
                self._jitter_lighting(stage)

                await omni.kit.app.get_app().next_update_async()

                # Capture label data for this frame
                cam_params = {}
                for cam_name, cam_prim in self._camera_camera_prims.items():
                    cam_params[cam_name] = self._get_camera_params(cam_prim)

                current_label = {
                    "frame_idx": frame_idx,
                    "state": state,
                    "cam_params": cam_params,
                }

                await rep.orchestrator.step_async(rt_subframes=rt_subframes)

                # Detect new images and write pending labels
                if pending_label is not None:
                    frame_entry = self._build_frame_entry(
                        pending_label, seq_id, camera_names, known_images
                    )
                    if frame_entry:
                        frames_data.append(frame_entry)

                # Update known images
                for cam_name in camera_names:
                    img_dir = self._get_image_dir(seq_id, cam_name)
                    known_images[cam_name] = set(
                        os.path.basename(f) for f in glob.glob(os.path.join(img_dir, "rgb_*.png"))
                    )

                pending_label = current_label

                # Advance physics
                state = self._physics.step(state)

                # Stop if stone has passed the post-hog cutoff
                if state is not None and state[0] < self._delivery_end_x:
                    state = None

            # Flush final frame
            if pending_label is not None and self._ext._is_running:
                await rep.orchestrator.step_async(rt_subframes=rt_subframes)
                frame_entry = self._build_frame_entry(
                    pending_label, seq_id, camera_names, known_images
                )
                if frame_entry:
                    frames_data.append(frame_entry)

            # Detach writers before next sequence
            self._detach_writers()

            # Write sequence JSON
            seq_data = self._build_sequence_json(seq_id, stone_color, frames_data)
            seq_json_path = os.path.join(self._output_dir, seq_id, "sequence.json")
            with open(seq_json_path, 'w') as f:
                json.dump(seq_data, f, indent=2)

            self._manifest_sequences.append({
                "id": seq_id,
                "num_frames": len(frames_data),
                "stone_color": stone_color,
            })

            print(f"  Completed {seq_id}: {len(frames_data)} frames")

        # Clean up Replicator graph
        self._cleanup_replicator(stage)

        # Re-ensure /Render/Settings exists so the RTX renderer doesn't
        # spam "failed getting a stage-id" after render products are gone
        self._ext._ensure_render_settings()

        # Write manifest
        self._write_manifest()
        print(f"\nRelease Tracking generation complete: {len(self._manifest_sequences)} sequences")

    # ------------------------------------------------------------------
    # Sequence initialization
    # ------------------------------------------------------------------

    def _init_sequence(self, stage, seq_idx):
        """Pick one stone, hide all others, create output dirs.

        Returns (active_stone_prim, color_str) or (None, None) on failure.
        """
        stones = self._ext._controllable_stones
        tracking_stones = [s for s in stones if s.GetName().lower() in ("stone_r1", "stone_y1")]
        if not tracking_stones:
            print("ERROR: No stone_r1 or stone_y1 found among controllable stones")
            return None, None
        active_stone = random.choice(tracking_stones)

        # Determine color from prim name
        name_lower = active_stone.GetName().lower()
        stone_color = "yellow" if ('_y' in name_lower or 'yellow' in name_lower) else "red"

        # Hide all stones, then show the active one
        for prim in stones:
            imageable = UsdGeom.Imageable(prim)
            if prim == active_stone:
                imageable.MakeVisible()
                for desc in Usd.PrimRange(prim):
                    desc_img = UsdGeom.Imageable(desc)
                    if desc_img and desc_img.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible:
                        desc_img.MakeVisible()
            else:
                imageable.MakeInvisible()
                # Park off-screen
                xform = UsdGeom.Xformable(prim)
                self._set_translate(xform, Gf.Vec3d(*HIDDEN_STONE_POS))

        # Make the curler2 follower visible (positioned each frame in _apply_stone_state)
        self._curler2_prim = stage.GetPrimAtPath(CURLER2_PRIM_PATH)
        if self._curler2_prim.IsValid():
            curler2_imageable = UsdGeom.Imageable(self._curler2_prim)
            curler2_imageable.MakeVisible()
            for desc in Usd.PrimRange(self._curler2_prim):
                desc_img = UsdGeom.Imageable(desc)
                if desc_img and desc_img.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible:
                    desc_img.MakeVisible()
            # Cache the curler2's authored resting position so we only ever
            # offset X/Y from it — scale, rotation and Z stay exactly as
            # authored in the base arena USD.
            self._cache_curler2_base_translate(self._curler2_prim)
        else:
            carb.log_warn(f"Curler2 prim not found at {CURLER2_PRIM_PATH}")
            self._curler2_prim = None

        # Create output directories
        seq_id = f"shot_{seq_idx:05d}"
        seq_dir = os.path.join(self._output_dir, seq_id)
        os.makedirs(seq_dir, exist_ok=True)

        for cam_name in self._get_camera_names():
            img_dir = os.path.join(seq_dir, cam_name.lower().replace(" ", "_"))
            os.makedirs(img_dir, exist_ok=True)
            # Clear any previous images
            for f in glob.glob(os.path.join(img_dir, "*")):
                os.remove(f)

        return active_stone, stone_color

    # ------------------------------------------------------------------
    # Replicator graph setup per sequence
    # ------------------------------------------------------------------

    async def _setup_render_graph(self, stage, camera_names):
        """Create cameras and render products ONCE for the entire run.

        Writers are NOT attached here — they are swapped per sequence via
        _attach_writers / _detach_writers so we never tear down render products.
        """
        # Remove any stale Replicator prim from a previous run
        self._cleanup_replicator(stage)
        await omni.kit.app.get_app().next_update_async()

        self._camera_xform_prims = {}
        self._camera_camera_prims = {}
        self._render_products = {}  # cam_name -> render_product
        self._active_writers = []   # writers currently attached

        with rep.new_layer():
            for cam_name in camera_names:
                cam = None
                if cam_name == CAMERA_OVERHEAD:
                    # Static overhead camera fixed above the house center.
                    # Camera only pans (rotates) to track the stone — never translates.
                    cam_x = self._house_center_x
                    cam_y = self._house_center_y
                    cam_z = USD_ORIGIN_Z + 900
                    cam = rep.create.camera(
                        position=(cam_x, cam_y, cam_z),
                        look_at=(cam_x, cam_y, USD_ORIGIN_Z),
                        name="ReleaseCamera_Overhead"
                    )
                    self._overhead_cam_pos = Gf.Vec3d(cam_x, cam_y, cam_z)
                elif cam_name == CAMERA_RELEASE_ZOOM:
                    # Release zoom camera: same overhead position as the main
                    # camera, but uses tighter zoom (longer focal lengths) to
                    # track the stone closely.  Only zoom, focus, and pan differ.
                    cam_x = self._house_center_x
                    cam_y = self._house_center_y
                    cam_z = USD_ORIGIN_Z + 900
                    cam = rep.create.camera(
                        position=(cam_x, cam_y, cam_z),
                        look_at=(cam_x, cam_y, USD_ORIGIN_Z),
                        name="ReleaseCamera_ReleaseZoom"
                    )
                    self._overhead_cam_pos = Gf.Vec3d(cam_x, cam_y, cam_z)
                elif cam_name == CAMERA_SIDE_BROADCAST:
                    cam = rep.create.camera(
                        position=(USD_ORIGIN_X, USD_ORIGIN_Y + 400, USD_ORIGIN_Z + 200),
                        look_at=(self._delivery_start_x, USD_ORIGIN_Y, USD_ORIGIN_Z),
                        name="ReleaseCamera_SideBroadcast"
                    )

                if not cam:
                    carb.log_error(f"Failed to create camera: {cam_name}")
                    continue

                # Find the camera prims
                prim_name = f"ReleaseCamera_{cam_name.replace(' ', '')}"
                for prim in stage.Traverse():
                    if prim.GetName().startswith(prim_name):
                        if prim.IsA(UsdGeom.Camera):
                            self._camera_camera_prims[cam_name] = prim
                        else:
                            self._camera_xform_prims[cam_name] = prim

                # Create render product (persistent for the entire run)
                cam_prim = self._camera_camera_prims.get(cam_name)
                if cam_prim:
                    rp = rep.create.render_product(
                        cam, (self._render_width, self._render_height)
                    )
                    self._render_products[cam_name] = rp

        # Let Hydra register the new render products before configuring settings
        await omni.kit.app.get_app().next_update_async()
        await omni.kit.app.get_app().next_update_async()

        # RTX settings (same as detection mode) — set once
        settings = carb.settings.get_settings()
        settings.set_int("/rtx/post/dlss/execMode", 0)
        settings.set_float("/rtx/post/resample/fractionalResolution", 1.0)
        settings.set_int("/rtx/post/aa/op", 2)
        settings.set_int("/rtx/materialDb/anisotropy", 16)
        settings.set_float("/rtx/materialDb/mipBias", -0.5)
        settings.set_bool("/rtx/hydra/subdivision/enabled", True)
        settings.set_int("/rtx/hydra/subdivision/refinementLevel", 1)
        settings.set_bool("/rtx/hydra/Tessellation/enabled", True)
        settings.set_int("/rtx/hydra/Tessellation/maxSubdivisionLevel", 2)
        settings.set_bool("/rtx/hydra/Tessellation/adaptiveTessellation", True)
        settings.set_bool("/rtx/hydra/faceCulling/enabled", False)
        settings.set_string("/rtx/rendermode", "RaytracedLighting")

        print(f"Render graph created: {len(self._render_products)} camera(s)")

    def _attach_writers(self, seq_id, camera_names):
        """Attach fresh BasicWriters pointing at this sequence's output dirs."""
        self._detach_writers()  # safety: detach any leftover writers
        for cam_name in camera_names:
            rp = self._render_products.get(cam_name)
            if not rp:
                continue
            img_dir = self._get_image_dir(seq_id, cam_name)
            writer = rep.WriterRegistry.get("BasicWriter")
            writer.initialize(output_dir=img_dir, rgb=True)
            writer.attach([rp])
            self._active_writers.append(writer)

    def _detach_writers(self):
        """Detach all active writers (between sequences)."""
        for writer in self._active_writers:
            try:
                writer.detach()
            except Exception:
                pass  # writer may already be detached
        self._active_writers = []

    def _cleanup_replicator(self, stage):
        """Tear down Replicator render products and graph cleanly.

        Simply removing /Replicator leaves the RTX renderer with dangling
        references, causing thousands of 'IRenderSettings::getRenderSettings
        failed getting a stage-id' errors.  We must detach writers, destroy
        render products through the Replicator API, and stop the orchestrator
        before removing the prim.
        """
        # 1. Detach any active writers
        self._detach_writers()

        # 2. Destroy render products through Replicator API
        for cam_name, rp in list(self._render_products.items()):
            try:
                rp.destroy()
            except Exception:
                pass
        self._render_products = {}

        # 3. Stop the orchestrator so it stops pumping frames
        try:
            rep.orchestrator.stop()
        except Exception:
            pass

        # 4. Now safe to remove the prim
        replicator_prim = stage.GetPrimAtPath("/Replicator")
        if replicator_prim.IsValid():
            stage.RemovePrim("/Replicator")

    # ------------------------------------------------------------------
    # Stone state application
    # ------------------------------------------------------------------

    def _apply_stone_state(self, stone_prim, state):
        """Set the stone's translate and orient xformOps from physics state."""
        x, y, z, vx, vy, vz, angle, omega = state

        xform = UsdGeom.Xformable(stone_prim)

        # Set translation
        self._set_translate(xform, Gf.Vec3d(x, y, z))

        # Set orientation: compose Z-rotation with the stone's base orient
        half_angle = angle / 2.0
        z_rot = Gf.Quatf(math.cos(half_angle), Gf.Vec3f(0, 0, math.sin(half_angle)))
        base = self._base_orient.get(stone_prim.GetPath())
        if base is not None:
            quat = z_rot * base
        else:
            quat = z_rot
        self._set_orient(xform, quat)

        # Trail the curler2 (delivering player) behind the stone.
        # Stones travel in -X, so "behind" is +X relative to the stone position.
        # Distance is the per-shot baseline until the stone reaches the hog line,
        # then grows linearly with distance traveled past it.
        curler2 = getattr(self, "_curler2_prim", None)
        if curler2 is not None and curler2.IsValid():
            trail_meters = self._curler2_trail_meters
            hog_x = getattr(self, "_hog_line_x", None)
            if hog_x is not None and x < hog_x:
                meters_past_hog = (hog_x - x) / SCALE_USD_PER_METER
                trail_meters += meters_past_hog * CURLER2_POST_HOG_GROWTH_PER_METER
            trail_x = x + trail_meters * SCALE_USD_PER_METER
            trail_y = y + CURLER2_LATERAL_OFFSET_METERS * SCALE_USD_PER_METER
            # Only the X/Y arena translation changes.  curler2 is authored with a
            # single xformOp:transform matrix (containing its scale + orientation)
            # followed by a unitsResolve rotateX; it has NO translate op.  We must
            # therefore write the new position into that matrix's translation row
            # rather than appending a translate op — an appended translate applies
            # in the figure's *rotated* local frame, which is exactly what made it
            # slide along arena-Y and detach from the stone.  The authored Z and
            # the rotation/scale in the matrix are preserved untouched.
            base_z = getattr(self, "_curler2_base_z", 0.0)
            self._set_curler2_world_xy(curler2, trail_x, trail_y, base_z)

    def _set_translate(self, xform, pos):
        """Set or create translate xformOp."""
        for op in xform.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(pos)
                return
        xform.AddTranslateOp().Set(pos)

    def _set_orient(self, xform, quat):
        """Set or create orient xformOp."""
        for op in xform.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                op.Set(quat)
                return
        xform.AddOrientOp().Set(quat)

    # Authored xformOps for curler2 — the matrix (scale + orientation +
    # translation) and the Y-up→Z-up unitsResolve rotation.  Any other op (in
    # particular a stale xformOp:translate left behind by an earlier build of
    # this extension) must be stripped: it is applied *after* the matrix in the
    # figure's rotated local frame and shifts the figure several meters off the
    # stone, which our matrix-only writes cannot override.
    CURLER2_AUTHORED_OPS = ("xformOp:transform", "xformOp:rotateX:unitsResolve")
    # Our size-boost op, kept alongside the authored ops by the sanitizer.
    CURLER2_SIZE_OP_NAME = "xformOp:scale:curler2_size"

    def _cache_curler2_base_translate(self, prim):
        """Sanitize curler2's xformOp stack, apply the size boost, and record
        its authored resting Z.

        curler2 is authored with a single xformOp:transform matrix (scale +
        orientation + translation) and a unitsResolve rotateX — it has no
        translate op.  We drop any unexpected ops (e.g. a stale translate from a
        prior run that survives hot-reload), then append our size-boost scale op
        as the *innermost* (last) op so it grows only the geometry and not the
        trailing translation, and finally capture the matrix's Z translation to
        reuse every frame.  The figure is authored at arena x,y (0,0).
        """
        xform = UsdGeom.Xformable(prim)

        # Locate (or create) our dedicated size op.
        size_op = next((op for op in xform.GetOrderedXformOps()
                        if op.GetOpName() == self.CURLER2_SIZE_OP_NAME), None)
        if size_op is None:
            size_op = xform.AddScaleOp(UsdGeom.XformOp.PrecisionFloat, "curler2_size")
        # Absolute set → idempotent, never compounds across reloads.
        size_op.Set(Gf.Vec3f(CURLER2_SIZE_MULTIPLIER,
                             CURLER2_SIZE_MULTIPLIER,
                             CURLER2_SIZE_MULTIPLIER))

        # Rebuild the op order: authored ops first, size op innermost (last),
        # dropping anything else (e.g. a stale translate).
        authored_ops = [op for op in xform.GetOrderedXformOps()
                        if op.GetOpName() in self.CURLER2_AUTHORED_OPS]
        xform.SetXformOpOrder(authored_ops + [size_op], xform.GetResetXformStack())

        base_z = 0.0
        for op in authored_ops:
            if op.GetOpType() == UsdGeom.XformOp.TypeTransform:
                m = op.Get()
                if m is not None:
                    base_z = float(m.ExtractTranslation()[2])
                break
        self._curler2_base_z = base_z

    def _set_curler2_world_xy(self, prim, world_x, world_y, world_z):
        """Move curler2 to an absolute arena position by overwriting only the
        translation row of its authored xformOp:transform matrix.

        curler2 sits directly under /World, so local == world.  Rewriting the
        matrix's translation (instead of appending a translate op, which would
        be applied in the figure's rotated local frame) keeps the authored
        scale and orientation intact while placing the figure at true arena
        X/Y.  The call is absolute, so it never accumulates between frames.
        """
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTransform:
                m = Gf.Matrix4d(op.Get())
                m.SetTranslateOnly(Gf.Vec3d(world_x, world_y, world_z))
                op.Set(m)
                return
        carb.log_warn("curler2 has no xformOp:transform to position")

    # ------------------------------------------------------------------
    # Camera tracking
    # ------------------------------------------------------------------

    def _apply_camera_tracking(self, state):
        """Pan (rotate) cameras from their fixed positions to track the stone."""
        x, y, z, *_ = state

        for cam_name, xform_prim in self._camera_xform_prims.items():
            xform = UsdGeom.Xformable(xform_prim)

            if cam_name == CAMERA_OVERHEAD:
                # Fixed position above house center — only pan to track stone.
                cam_pos = self._overhead_cam_pos
                target = Gf.Vec3d(x, y, USD_ORIGIN_Z)
                up_vec = Gf.Vec3d(-1, 0, 0)
            elif cam_name == CAMERA_RELEASE_ZOOM:
                # Same overhead position — only zoom/focus/pan differ.
                cam_pos = self._overhead_cam_pos
                target = Gf.Vec3d(x, y, USD_ORIGIN_Z)
                up_vec = Gf.Vec3d(-1, 0, 0)
            elif cam_name == CAMERA_SIDE_BROADCAST:
                cam_pos = Gf.Vec3d(self._house_center_x, y + 400, z + 200)
                target = Gf.Vec3d(x, y, z)
                up_vec = Gf.Vec3d(0, 0, 1)
            else:
                continue

            view_mtx = Gf.Matrix4d()
            view_mtx.SetLookAt(cam_pos, target, up_vec)
            xform_mtx = view_mtx.GetInverse()

            xform.ClearXformOpOrder()
            xform.AddTransformOp().Set(xform_mtx)

    # ------------------------------------------------------------------
    # Camera parameters and projection (reuse extension helpers)
    # ------------------------------------------------------------------

    def _get_camera_params(self, camera_prim):
        """Extract camera axes and lens parameters for projection."""
        xform_cache = UsdGeom.XformCache()
        cam_world = xform_cache.GetLocalToWorldTransform(camera_prim)
        cam_pos = Gf.Vec3d(cam_world[3][0], cam_world[3][1], cam_world[3][2])

        cam_right = Gf.Vec3d(cam_world[0][0], cam_world[0][1], cam_world[0][2]).GetNormalized()
        cam_up = Gf.Vec3d(cam_world[1][0], cam_world[1][1], cam_world[1][2]).GetNormalized()
        cam_fwd = -Gf.Vec3d(cam_world[2][0], cam_world[2][1], cam_world[2][2]).GetNormalized()

        usd_cam = UsdGeom.Camera(camera_prim)
        focal_length = usd_cam.GetFocalLengthAttr().Get()
        h_aperture = usd_cam.GetHorizontalApertureAttr().Get()

        return cam_pos, cam_right, cam_up, cam_fwd, focal_length, h_aperture

    def _project_to_screen(self, world_pt, cam_params):
        """Project a 3D point to 2D screen coordinates. Returns (px, py) or None."""
        cam_pos, cam_right, cam_up, cam_fwd, focal_length, h_aperture = cam_params

        to_pt = world_pt - cam_pos
        depth = Gf.Dot(to_pt, cam_fwd)
        if depth <= 0:
            return None

        right = Gf.Dot(to_pt, cam_right)
        up = Gf.Dot(to_pt, cam_up)

        effective_v_aperture = h_aperture * (float(self._render_height) / float(self._render_width))

        ndc_x = (right * 2.0 * focal_length) / (depth * h_aperture)
        ndc_y = (up * 2.0 * focal_length) / (depth * effective_v_aperture)

        px = (ndc_x + 1.0) * 0.5 * self._render_width
        py = (1.0 - ndc_y) * 0.5 * self._render_height
        return px, py

    # ------------------------------------------------------------------
    # 3D OBB computation and projection
    # ------------------------------------------------------------------

    def _compute_obb_corners_world(self, state):
        """Compute the 8 corners of the oriented bounding box in world space.

        The OBB is defined by STONE_HALF_EXTENTS, centered at the stone position
        (with Z offset for half-height), rotated by the stone's current angle.
        """
        x, y, z, vx, vy, vz, angle, omega = state
        hx, hy, hz = STONE_HALF_EXTENTS

        # Center of the OBB (stone center, offset up by half-height)
        cx, cy, cz = x, y, z + hz

        # Rotation matrix around Z axis
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        # 8 corners in local space, then rotated and translated
        local_corners = [
            (-hx, -hy, -hz), (+hx, -hy, -hz), (+hx, +hy, -hz), (-hx, +hy, -hz),
            (-hx, -hy, +hz), (+hx, -hy, +hz), (+hx, +hy, +hz), (-hx, +hy, +hz),
        ]

        world_corners = []
        for lx, ly, lz in local_corners:
            # Rotate around Z
            rx = lx * cos_a - ly * sin_a
            ry = lx * sin_a + ly * cos_a
            rz = lz
            world_corners.append(Gf.Vec3d(cx + rx, cy + ry, cz + rz))

        return world_corners, (cx, cy, cz)

    def _compute_frame_label(self, state, cam_params_dict, seq_id, camera_names, known_images):
        """Compute full label data for one frame."""
        x, y, z, vx, vy, vz, angle, omega = state
        half_angle = angle / 2.0
        quat_w = math.cos(half_angle)
        quat_z = math.sin(half_angle)

        obb_corners, obb_center = self._compute_obb_corners_world(state)

        # Per-camera 2D projections
        camera_labels = {}
        for cam_name in camera_names:
            if cam_name not in cam_params_dict:
                continue
            cam_params = cam_params_dict[cam_name]

            # Project 8 OBB corners to 2D
            corners_2d = []
            for corner in obb_corners:
                pt = self._project_to_screen(corner, cam_params)
                if pt is not None:
                    corners_2d.append([round(pt[0], 2), round(pt[1], 2)])
                else:
                    corners_2d.append(None)

            # Compute AABB from projected corners
            valid_xs = [c[0] for c in corners_2d if c is not None]
            valid_ys = [c[1] for c in corners_2d if c is not None]

            bbox_2d_yolo = None
            if len(valid_xs) >= 2:
                x_min = max(0.0, min(valid_xs))
                y_min = max(0.0, min(valid_ys))
                x_max = min(float(self._render_width), max(valid_xs))
                y_max = min(float(self._render_height), max(valid_ys))

                if x_max > x_min and y_max > y_min:
                    w_n = (x_max - x_min) / self._render_width
                    h_n = (y_max - y_min) / self._render_height
                    cx_n = ((x_min + x_max) / 2.0) / self._render_width
                    cy_n = ((y_min + y_max) / 2.0) / self._render_height
                    bbox_2d_yolo = [
                        round(cx_n, 6), round(cy_n, 6),
                        round(w_n, 6), round(h_n, 6),
                    ]

            camera_labels[cam_name] = {
                "bbox_2d_corners_8": corners_2d,
                "bbox_2d_yolo": bbox_2d_yolo,
            }

        return {
            "position_usd": [round(x, 4), round(y, 4), round(z, 4)],
            "orientation_quat_wxyz": [round(quat_w, 6), 0.0, 0.0, round(quat_z, 6)],
            "velocity_mps": [round(vx, 6), round(vy, 6), round(vz, 6)],
            "angular_velocity_rps": [0.0, 0.0, round(omega, 6)],
            "speed_mps": round(math.sqrt(vx * vx + vy * vy), 6),
            "obb_3d": {
                "center_usd": [round(obb_center[0], 4), round(obb_center[1], 4), round(obb_center[2], 4)],
                "half_extents": list(STONE_HALF_EXTENTS),
                "orientation_quat_wxyz": [round(quat_w, 6), 0.0, 0.0, round(quat_z, 6)],
            },
            "cameras": camera_labels,
        }

    # ------------------------------------------------------------------
    # Frame entry building (handles pending_label + image detection)
    # ------------------------------------------------------------------

    def _build_frame_entry(self, pending_label, seq_id, camera_names, known_images):
        """Match the pending label with newly flushed images. Returns frame dict or None."""
        frame_idx = pending_label["frame_idx"]
        state = pending_label["state"]
        cam_params = pending_label["cam_params"]

        # Detect new images per camera
        image_files = {}
        for cam_name in camera_names:
            img_dir = self._get_image_dir(seq_id, cam_name)
            current = set(os.path.basename(f) for f in glob.glob(os.path.join(img_dir, "rgb_*.png")))
            new_imgs = sorted(current - known_images.get(cam_name, set()))
            if new_imgs:
                cam_subdir = cam_name.lower().replace(" ", "_")
                image_files[cam_name] = f"{cam_subdir}/{new_imgs[0]}"

        if not image_files:
            return None

        # Compute label data
        stone_label = self._compute_frame_label(state, cam_params, seq_id, camera_names, known_images)

        entry = {
            "frame_idx": frame_idx,
            "image_files": image_files,
            "stone": stone_label,
        }

        return entry

    # ------------------------------------------------------------------
    # Sequence JSON and manifest
    # ------------------------------------------------------------------

    def _build_sequence_json(self, seq_id, stone_color, frames_data):
        """Build the complete sequence JSON structure."""
        physics = self._physics
        return {
            "sequence_id": seq_id,
            "metadata": {
                "fps": SIMULATION_FPS,
                "resolution": [self._render_width, self._render_height],
                "num_frames": len(frames_data),
                "stone_color": stone_color,
                "initial_speed_mps": round(physics.initial_speed, 6),
                "initial_velocity_mps": [
                    round(-physics.initial_speed, 6),
                    0.0,
                    0.0,
                ],
                "initial_angular_velocity_rps": [
                    0.0, 0.0, round(physics.angular_velocity, 6),
                ],
                "base_mu": round(physics.base_mu, 6),
                "front_rear_ratio": round(physics.front_rear_ratio, 4),
                "camera_zoom_factor": round(self._seq_zoom_factor, 4),
            },
            "camera_preset": self._camera_preset,
            "frames": frames_data,
        }

    def _write_manifest(self):
        """Write the root manifest.json indexing all sequences."""
        total_frames = sum(s["num_frames"] for s in self._manifest_sequences)
        manifest = {
            "dataset": "release_tracking",
            "version": "2.0",
            "total_sequences": len(self._manifest_sequences),
            "total_frames": total_frames,
            "resolution": [self._render_width, self._render_height],
            "camera_preset": self._camera_preset,
            "parameter_ranges": {
                "speed_mps": [INITIAL_SPEED_MIN, INITIAL_SPEED_MAX],
                "angular_vel_rads": [ANGULAR_VEL_MIN, ANGULAR_VEL_MAX],
                "base_mu": [BASE_MU_MIN, BASE_MU_MAX],
                "front_rear_ratio": [FRONT_REAR_RATIO_MIN, FRONT_REAR_RATIO_MAX],
                "camera_zoom": [CAM_ZOOM_MIN, CAM_ZOOM_MAX],
                "start_y_range_usd": START_Y_RANGE,
            },
            "sequences": self._manifest_sequences,
        }
        manifest_path = os.path.join(self._output_dir, "manifest.json")
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        print(f"Manifest written: {manifest_path}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_delivery_start_x(self, stage):
        """Read the hog line prim's X position and return a start X that is
        PRE_HOG_BUFFER_METERS before (in the +X / delivery direction) the hog line.
        Also computes the house center for camera placement.

        Returns the USD X coordinate or None if the hog line prim is missing.
        """
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

        hog_prim = stage.GetPrimAtPath(HOG_LINE_PRIM_PATH)
        if not hog_prim.IsValid():
            carb.log_error(f"Hog line prim not found: {HOG_LINE_PRIM_PATH}")
            return None

        bbox = bbox_cache.ComputeWorldBound(hog_prim)
        rng = bbox.ComputeAlignedRange()
        if rng.IsEmpty():
            carb.log_error("Hog line prim has empty bounding box.")
            return None

        # Hog line center X (stones travel in -X, so hog line's X is the crossing point)
        hog_x = (rng.GetMin()[0] + rng.GetMax()[0]) / 2.0
        self._hog_line_x = hog_x
        # Start 1m before the hog line (in the +X direction)
        start_x = hog_x + PRE_HOG_BUFFER_METERS * SCALE_USD_PER_METER
        # End past the hog line (in the -X direction)
        self._delivery_end_x = hog_x - POST_HOG_BUFFER_METERS * SCALE_USD_PER_METER

        # Compute house center for camera placement
        house_prim = stage.GetPrimAtPath(HOUSE_RINGS_PRIM_PATH)
        if house_prim.IsValid():
            house_bbox = bbox_cache.ComputeWorldBound(house_prim)
            house_rng = house_bbox.ComputeAlignedRange()
            if not house_rng.IsEmpty():
                self._house_center_x = (house_rng.GetMin()[0] + house_rng.GetMax()[0]) / 2.0
                self._house_center_y = (house_rng.GetMin()[1] + house_rng.GetMax()[1]) / 2.0
                print(f"House center: X={self._house_center_x:.1f}, Y={self._house_center_y:.1f}")
            else:
                self._house_center_x = hog_x - 400  # fallback estimate
                self._house_center_y = USD_ORIGIN_Y
        else:
            carb.log_warn(f"House rings prim not found: {HOUSE_RINGS_PRIM_PATH}, using estimate")
            self._house_center_x = hog_x - 400
            self._house_center_y = USD_ORIGIN_Y

        print(f"Hog line X = {hog_x:.1f}, delivery start X = {start_x:.1f} "
              f"({PRE_HOG_BUFFER_METERS}m before hog), end X = {self._delivery_end_x:.1f} "
              f"({POST_HOG_BUFFER_METERS}m past hog)")
        return start_x

    def _get_camera_names(self):
        """Return list of camera names for the current preset."""
        if self._camera_preset == CAMERA_MULTI_VIEW:
            return [CAMERA_RELEASE_ZOOM, CAMERA_OVERHEAD, CAMERA_SIDE_BROADCAST]
        elif self._camera_preset == CAMERA_RELEASE_ZOOM:
            return [CAMERA_RELEASE_ZOOM]
        elif self._camera_preset == CAMERA_SIDE_BROADCAST:
            return [CAMERA_SIDE_BROADCAST]
        else:
            return [CAMERA_OVERHEAD]

    def _get_image_dir(self, seq_id, cam_name):
        """Get the image output directory for a camera in a sequence."""
        cam_subdir = cam_name.lower().replace(" ", "_")
        return os.path.join(self._output_dir, seq_id, cam_subdir)

    def _randomize_camera_intrinsics_mild(self, camera_prim, cam_name=None):
        """Per-sequence camera intrinsic randomization with zoom factor.

        Uses wider focal length range (15-45mm) to produce small stone sizes
        matching real broadcast footage (15-40px at wide end).
        The Release Zoom preset uses a tighter (longer) focal length range.
        """
        if not camera_prim or not camera_prim.IsValid():
            return

        usd_camera = UsdGeom.Camera(camera_prim)

        if cam_name == CAMERA_RELEASE_ZOOM:
            # Tighter zoom for release tracking: longer focal lengths
            base_focal = random.uniform(RELEASE_ZOOM_FOCAL_MIN, RELEASE_ZOOM_FOCAL_MAX)
        else:
            # Standard range: 15mm (very wide) to 45mm (normal)
            base_focal = random.uniform(15.0, 45.0)

        self._seq_base_focal = base_focal * self._seq_zoom_factor
        usd_camera.GetFocalLengthAttr().Set(self._seq_base_focal)

        fstop = random.uniform(4.0, 16.0)
        usd_camera.GetFStopAttr().Set(fstop)

        focus_distance = random.uniform(400.0, 1200.0)
        usd_camera.GetFocusDistanceAttr().Set(focus_distance)

    def _apply_per_frame_camera_jitter(self, state):
        """Apply small per-frame look-at jitter and focal length variation.

        Camera position stays fixed — only the look-at target and focal length
        are perturbed to simulate subtle broadcast camera shake.
        Must be called AFTER _apply_camera_tracking so it layers on top.
        """
        x, y, z, *_ = state

        # Focal length jitter (tiny per-frame variation around sequence base)
        if self._camera_camera_prims:
            for cam_prim in self._camera_camera_prims.values():
                usd_cam = UsdGeom.Camera(cam_prim)
                jittered_focal = self._seq_base_focal + random.uniform(
                    -CAM_JITTER_FOCAL, CAM_JITTER_FOCAL
                )
                usd_cam.GetFocalLengthAttr().Set(max(10.0, jittered_focal))

        # Look-at jitter: offset the target slightly (no positional translation)
        for cam_name, xform_prim in self._camera_xform_prims.items():
            xform = UsdGeom.Xformable(xform_prim)

            if cam_name == CAMERA_OVERHEAD:
                cam_pos = self._overhead_cam_pos
                jitter_y = random.uniform(-CAM_JITTER_XY, CAM_JITTER_XY)
                jitter_x = random.uniform(-CAM_JITTER_Z, CAM_JITTER_Z)
                target = Gf.Vec3d(x + jitter_x, y + jitter_y, USD_ORIGIN_Z)
                up_vec = Gf.Vec3d(-1, 0, 0)
            elif cam_name == CAMERA_RELEASE_ZOOM:
                cam_pos = self._overhead_cam_pos
                jitter_y = random.uniform(-CAM_JITTER_XY, CAM_JITTER_XY)
                jitter_x = random.uniform(-CAM_JITTER_Z, CAM_JITTER_Z)
                target = Gf.Vec3d(x + jitter_x, y + jitter_y, USD_ORIGIN_Z)
                up_vec = Gf.Vec3d(-1, 0, 0)
            elif cam_name == CAMERA_SIDE_BROADCAST:
                cam_pos = Gf.Vec3d(self._house_center_x, y + 400, z + 200)
                jitter_x = random.uniform(-CAM_JITTER_XY, CAM_JITTER_XY)
                jitter_z = random.uniform(-CAM_JITTER_Z, CAM_JITTER_Z)
                target = Gf.Vec3d(x + jitter_x, y, z + jitter_z)
                up_vec = Gf.Vec3d(0, 0, 1)
            else:
                continue

            view_mtx = Gf.Matrix4d()
            view_mtx.SetLookAt(cam_pos, target, up_vec)
            xform_mtx = view_mtx.GetInverse()
            xform.ClearXformOpOrder()
            xform.AddTransformOp().Set(xform_mtx)

    def _jitter_lighting(self, stage):
        """Small per-frame lighting jitter to simulate arena light flicker."""
        dome_prim = stage.GetPrimAtPath("/World/DomeLight")
        if dome_prim.IsValid():
            dome_light = UsdLux.DomeLight(dome_prim)
            current = dome_light.GetIntensityAttr().Get()
            if current:
                jitter = current * random.uniform(-0.03, 0.03)
                dome_light.GetIntensityAttr().Set(current + jitter)
