# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary

"""Duplicate the two canonical curling-stone prims (stone_r1, stone_y1)
seven times each, producing stone_r2..stone_r8 and stone_y2..stone_y8
under /World/Stones/. Used to rebuild the set expected by the generator
after the other stones have been deleted."""

import carb
import omni.usd
import omni.kit.commands


STONES_PARENT = "/World/Stones"
COLORS = ("r", "y")
TARGET_INDICES = range(2, 9)  # 2..8 inclusive


def duplicate_stones():
    """Duplicate stone_r1 and stone_y1 to produce stone_{r,y}2..8.

    Skips destination prims that already exist. Returns the number of
    new prims created."""
    stage = omni.usd.get_context().get_stage()
    if not stage:
        carb.log_warn("Duplicate Stones: no USD stage is open.")
        print("Duplicate Stones: no USD stage is open.")
        return 0

    created = 0
    skipped = 0
    for color in COLORS:
        src_path = f"{STONES_PARENT}/stone_{color}1"
        src_prim = stage.GetPrimAtPath(src_path)
        if not src_prim.IsValid():
            carb.log_warn(f"Duplicate Stones: source prim missing: {src_path}")
            print(f"Duplicate Stones: source prim missing: {src_path}")
            continue

        for idx in TARGET_INDICES:
            dst_path = f"{STONES_PARENT}/stone_{color}{idx}"

            if stage.GetPrimAtPath(dst_path).IsValid():
                skipped += 1
                print(f"Duplicate Stones: {dst_path} already exists, skipping.")
                continue

            try:
                omni.kit.commands.execute(
                    "CopyPrim",
                    path_from=src_path,
                    path_to=dst_path,
                    exclusive_select=False,
                    copy_to_introducing_layer=False,
                )
            except Exception as e:
                carb.log_error(
                    f"Duplicate Stones: CopyPrim failed {src_path} -> {dst_path}: {e}"
                )
                print(
                    f"Duplicate Stones: CopyPrim failed {src_path} -> {dst_path}: {e}"
                )
                continue

            # CopyPrim may auto-rename if a sibling of that name exists on
            # another layer. Confirm the prim really landed at dst_path.
            if not stage.GetPrimAtPath(dst_path).IsValid():
                carb.log_error(
                    f"Duplicate Stones: expected prim at {dst_path} after CopyPrim, "
                    f"but it is not present."
                )
                print(
                    f"Duplicate Stones: expected prim at {dst_path} after CopyPrim, "
                    f"but it is not present."
                )
                continue

            created += 1
            carb.log_info(f"Duplicate Stones: {src_path} -> {dst_path}")
            print(f"Duplicate Stones: {src_path} -> {dst_path}")

    summary = (
        f"Duplicate Stones complete: {created} created, {skipped} already existed."
    )
    carb.log_info(summary)
    print(summary)
    return created
