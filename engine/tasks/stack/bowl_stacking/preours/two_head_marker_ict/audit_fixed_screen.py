"""Measure the old FIX image-plane occluder on the 50 seeded first observations."""
import argparse
import csv
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from camera_rig import SCREEN_SIZE_PX, Rig, fixed_screen
from eval_camera_mix import LEMON_SEED
from eval_rollout import XY_BOUNDS, Trial
from replay_dataset import SIZE, Scene, write_json


def montage(path, examples, frames):
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18, index=2)
    bold = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 22, index=2)
    labels = {"none": "未遮住", "partial": "部分遮住", "full": "完全遮住"}
    tile_w, tile_h, left, top, gap = 320, 180, 16, 74, 8
    image = Image.new("RGB", (left*2+tile_w*3+gap*2, top+(tile_h+42)*len(examples)+12), "white")
    draw = ImageDraw.Draw(image)
    draw.text((left, 5), "固定灰块对柠檬的首帧遮挡", font=bold, fill="#171b1e")
    for i, name in enumerate(["FIX · 加灰块前", "FIX · 加灰块后", "右侧 · 同一时刻"]):
        draw.text((left+i*(tile_w+gap), 40), name, font=font, fill="#37434a")
    for j, row in enumerate(examples):
        y = top+j*(tile_h+42)
        for i, frame in enumerate(frames[row["trial"]]):
            image.paste(Image.fromarray(frame), (left+i*(tile_w+gap), y))
        text = (f'{labels[row["coverage_class"]]}    试次 {row["trial"]:02}    '
                f'FIX 灰块盖住 {row["fix_lemon_covered_px"]}/{row["fix_lemon_before_px"]} 像素'
                f'（{100*row["covered_fraction"]:.1f}%）    右侧可见 {row["right_lemon_px"]} 像素')
        draw.text((left, y+tile_h+4), text, font=font, fill="#24333d")
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "calibration", "reset-episode", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.reset_episode) as record:
        initial = record["T_marker_grasp"][0]
    xy = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (50, 2))
    scene = Scene(args.scene, SIZE[0])
    env = Rig(scene, args.scene, args.calibration)
    rows, frames = [], []
    try:
        texture = env.table.texture_for(np.eye(4))
        env.table.display(texture)
        probe = fixed_screen(np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8), env.cameras[0], env.all_k[0])
        screen = probe.any(axis=-1)
        y, x = np.nonzero(screen)
        rect = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
        assert screen.sum() == np.prod(SCREEN_SIZE_PX)
        for i, position in enumerate(xy):
            trial = Trial(env, i, position, initial, LEMON_SEED)
            scene.data = trial.data
            hand = env.hand_pose(trial.data)
            fix = scene.rgb("head")
            fix_labels, _ = scene.class_mask()
            right, right_labels = env.right_rgb(texture)
            screened, _ = env.capture(hand, trial.grasp, (0, 1), texture, screen=True)
            np.testing.assert_array_equal(right, screened[1])
            np.testing.assert_array_equal(fix[~screen], screened[0][~screen])
            np.testing.assert_array_equal(probe[screen], screened[0][screen])
            mask = fix_labels == 2
            visible, covered = int(mask.sum()), int((mask & screen).sum())
            category = ("no_visible_lemon" if not visible else "none" if not covered else
                        "full" if covered == visible else "partial")
            rows.append(dict(trial=i, initial_x_m=float(position[0]), initial_y_m=float(position[1]),
                             fix_lemon_before_px=visible, fix_lemon_covered_px=covered,
                             fix_lemon_after_px=visible-covered, covered_fraction=covered/visible if visible else None,
                             coverage_class=category, right_lemon_px=int((right_labels == 2).sum())))
            frames.append((fix, screened[0], right))
    finally:
        env.close()
    with (args.out/"per_trial.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = {k: sum(r["coverage_class"] == k for r in rows) for k in ("none", "partial", "full", "no_visible_lemon")}
    examples = []
    for category in ("none", "partial", "full"):
        group = [r for r in rows if r["coverage_class"] == category]
        if group:
            row = min(group, key=lambda r: (abs(r["covered_fraction"]-.5), -r["fix_lemon_before_px"], r["trial"]))
            examples.append(row)
    montage(args.out/"fixed_screen_examples.png", examples, frames)
    right_pixels = [r["right_lemon_px"] for r in rows]
    write_json(args.out/"summary.json", dict(
        trials=len(rows), lemon_seed=LEMON_SEED, marker="fixed", frame="0, after reset settling, before any policy action",
        rgb_columns=["unobstructed FIX", "screened FIX", "simultaneous right"], screen_rgb=[71,73,75],
        screen_size_px=list(SCREEN_SIZE_PX), screen_xyxy_half_open=rect, image_wh=list(SIZE),
        mask_source="MuJoCo visible geom class 2 (fruit), old compact views",
        denominator="FIX visible lemon before artificial screen", counts=counts, examples=examples,
        right_visible_trials=sum(v>0 for v in right_pixels), right_lemon_px_min=min(right_pixels),
        right_lemon_px_median=float(np.median(right_pixels)), right_lemon_px_max=max(right_pixels),
        pooled_coverage=sum(r["fix_lemon_covered_px"] for r in rows)/sum(r["fix_lemon_before_px"] for r in rows)))


if __name__ == "__main__":
    main()
