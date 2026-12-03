#!/usr/bin/env python3
"""Generate independent identity reference candidates and a labeled contact sheet."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comfy_client import ROOT, ComfyClient, ComfyError
from scripts.edit_image import WORKFLOW, build_edit_workflow, download_images

# Keep angle and expression changes separate. Every generation uses the ORIGINAL.
VIEWS = {
    "front": "Straight-on head-and-shoulders portrait, neutral relaxed face.",
    "three_quarter_left": "Head-and-shoulders portrait, head turned 45 degrees toward image left, neutral expression.",
    "three_quarter_right": "Head-and-shoulders portrait, head turned 45 degrees toward image right, neutral expression.",
    "profile_left": "True 90-degree side profile facing image left, neutral expression, visible nose and chin silhouette.",
    "profile_right": "True 90-degree side profile facing image right, neutral expression, visible nose and chin silhouette.",
    "smile": "Front head-and-shoulders portrait with a gentle closed-mouth smile.",
    "laugh": "Front head-and-shoulders portrait with a natural joyful open-mouth smile.",
    "serious": "Front head-and-shoulders portrait, attentive serious expression, relaxed mouth.",
    "surprised": "Front head-and-shoulders portrait, mildly surprised expression, subtle raised eyebrows.",
    "waist_up": "Front waist-up portrait, natural upright posture, both arms relaxed and visible.",
    "full_front": "Full-body front view, standing naturally, entire head, arms, legs and shoes visible with margin.",
    "full_three_quarter": "Full-body standing view turned 45 degrees toward image left, head to shoes fully visible.",
    "full_side_left": "Full-body standing side view facing image left, head to shoes fully visible.",
    "full_side_right": "Full-body standing side view facing image right, head to shoes fully visible.",
    "full_back": "Full-body back view, facing away, head to shoes fully visible; consistent hair and clothing.",
    "looking_up": "Head-and-shoulders portrait, head tilted slightly upward, eyes looking upward.",
    "looking_down": "Head-and-shoulders portrait, head tilted slightly downward, eyes looking downward.",
    "speaking": "Front head-and-shoulders portrait, lips parted naturally as if speaking, relaxed expression.",
}
CORE = tuple(VIEWS)[:12]
COMMON = (
    "Use the supplied image as the sole identity reference. Make exactly one photorealistic "
    "reference photograph of the same adult character. Preserve visible facial proportions, "
    "eye shape and spacing, nose, lips, jawline, skin tone, hair color, hairline and hair texture. "
    "Keep the same visible clothing, makeup and accessories where possible. Where the source "
    "does not show the body or clothing, infer conservative consistent details. "
    "Change only the requested angle, framing, posture or expression. Neutral plain studio background, "
    "soft even diffuse lighting, natural skin texture, anatomically plausible proportions. "
    "No collage, no text, no labels, no watermark, no additional people."
)
NEGATIVE = (
    "different identity, face swap, changed ethnicity, changed age, different hairstyle, "
    "beauty filter, plastic skin, exaggerated expression, distorted face, extra limbs, "
    "duplicate person, collage, grid, cropped head, text, watermark"
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def select_views(preset, requested):
    names = tuple(requested) if requested else (CORE if preset == "core" else tuple(VIEWS))
    if len(set(names)) != len(names) or any(name not in VIEWS for name in names):
        raise ValueError("Unknown or duplicate view")
    return names


def make_graph(template, image, view, args, prefix):
    # Stable seed per view: selecting/reordering a subset never changes another shot.
    seed = (args.seed + list(VIEWS).index(view)) % (2**64)
    return build_edit_workflow(
        template, image, COMMON + "\n" + VIEWS[view],
        negative=NEGATIVE, seed=seed, steps=args.steps, cfg=args.cfg,
        resolution=args.resolution, width=args.width, height=args.height,
        prefix=prefix, unet=args.unet, clip=args.clip, vae=args.vae,
    )


def valid_png(path, size):
    try:
        with Image.open(path) as im:
            if im.format != "PNG" or im.size != tuple(size):
                return False
            im.load()
        return True
    except (OSError, ValueError):
        return False


def make_contact_sheet(out, source, completed):
    items = [("ORIGINAL", source)] + [(view, out / completed[view]["image"])
                                      for view in VIEWS if view in completed]
    cols = 4
    cell_w, cell_h, label_h = 240, 360, 30
    rows = math.ceil(len(items) / cols)
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), "#20242b")
    draw = ImageDraw.Draw(canvas)
    for index, (label, path) in enumerate(items):
        x = (index % cols) * cell_w
        y = (index // cols) * (cell_h + label_h)
        with Image.open(path) as im:
            thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (cell_w - 8, cell_h - 8))
        canvas.paste(thumb, (x + (cell_w - thumb.width) // 2, y + (cell_h - thumb.height) // 2))
        draw.text((x + 8, y + cell_h + 5), label.replace("_", " "), fill="white")
    temp = out / "character_sheet.tmp.png"
    canvas.save(temp)
    os.replace(temp, out / "character_sheet.png")


def collect(out, source, config):
    completed = {}
    for view in VIEWS:
        shot = out / "views" / view
        result = shot / "result.json"
        image = shot / "reference.png"
        if not result.exists():
            continue
        data = json.loads(result.read_text(encoding="utf-8"))
        if valid_png(image, [config["width"], config["height"]]) and digest(image) == data["sha256"]:
            completed[view] = {
                "image": image.relative_to(out).as_posix(),
                "sha256": data["sha256"],
                "prompt_id": data["prompt_id"],
                "direction": VIEWS[view],
                "status": "candidate",
            }
    make_contact_sheet(out, source, completed)
    write_json(out / "character.json", {
        "name": config["name"], "source": source.relative_to(out).as_posix(),
        "source_sha256": config["source_sha256"],
        "views": completed, "identity_review_required": True,
        "contact_sheet": "character_sheet.png",
    })
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "inputs/reference.png")
    parser.add_argument("--name", default="Linh An")
    parser.add_argument("--url", default=os.environ.get("COMFY_URL", "http://127.0.0.1:8888"))
    parser.add_argument("--workflow", type=Path, default=WORKFLOW)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/linh_an_character")
    parser.add_argument("--preset", choices=["core", "full"], default="core")
    parser.add_argument("--views", nargs="+", choices=list(VIEWS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--cfg", type=float, default=1)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=3600)
    for field in ("unet", "clip", "vae"):
        parser.add_argument("--" + field)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    if not args.name.strip():
        parser.error("character name must not be empty")
    views = select_views(args.preset, args.views)
    with Image.open(args.image) as im:
        if im.format not in ("PNG", "JPEG", "WEBP"):
            raise ValueError("Use a PNG, JPEG or WebP source image")
        im.load()
        source_format = im.format.lower().replace("jpeg", "jpg")
    template = json.loads(args.workflow.read_text(encoding="utf-8"))
    out = args.output_dir.resolve()
    client = ComfyClient(args.url)
    config = {key: getattr(args, key) for key in
              ("name", "seed", "steps", "cfg", "resolution", "width", "height", "unet", "clip", "vae")}
    config.update(source_sha256=digest(args.image), source_format=source_format,
                  workflow_sha256=digest(args.workflow), url=args.url.rstrip("/"),
                  prompt_sha256=hashlib.sha256(json.dumps([COMMON, NEGATIVE, VIEWS]).encode()).hexdigest())
    graphs = {view: make_graph(template, args.image.name, view, args, "character/check")
              for view in views}
    if args.check:
        for graph in graphs.values():
            client.preflight(graph)
        print("Preflight OK (no uploads or rendering).")
        return 0
    if args.dry_run:
        dry = out / "dry_run"
        dry.mkdir(parents=True, exist_ok=True)
        for view, graph in graphs.items():
            write_json(dry / (view + ".json"), graph)
        write_json(dry / "plan.json", {"config": config, "views": list(views)})
        print(f"Dry run: {dry}")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("Different source, server, workflow or settings; choose a new output directory")
    else:
        write_json(manifest, config)
    source = out / ("source." + source_format)
    if not source.exists():
        shutil.copyfile(args.image, source)
    if digest(source) != config["source_sha256"]:
        raise ValueError("Stored source does not match run manifest")
    completed = collect(out, source, config)
    uploaded = None
    for view in views:
        if view in completed:
            print(f"{view}: already complete", flush=True)
            continue
        shot = out / "views" / view
        shot.mkdir(parents=True, exist_ok=True)
        submission_file = shot / "submission.json"
        if submission_file.exists():
            submission = json.loads(submission_file.read_text(encoding="utf-8"))
        else:
            client.preflight(graphs[view])
            if uploaded is None:
                uploaded = client.upload(source)
            graph = make_graph(template, uploaded, view, args,
                               f"character/{config['source_sha256'][:12]}/{view}")
            write_json(shot / "workflow_api.json", graph)
            submission = client.submit(graph)
            write_json(submission_file, submission)
        print(f"{view}: {submission['prompt_id']}", flush=True)
        history = client.wait(submission["prompt_id"], shot, timeout=args.timeout)
        candidate = download_images(client, history, shot)[0]
        if not valid_png(candidate, [args.width, args.height]):
            raise ComfyError(f"{view}: invalid PNG or unexpected dimensions")
        final = shot / "reference.png"
        os.replace(candidate, final)
        write_json(shot / "result.json", {
            "prompt_id": submission["prompt_id"], "sha256": digest(final),
        })
        completed = collect(out, source, config)
    print(f"Character sheet: {out / 'character_sheet.png'} ({len(completed)} candidates)")
    print("Review identity and anatomy manually before using candidates as references.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ComfyError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Stopped waiting; rerun with the same settings and output directory to resume.", file=sys.stderr)
        sys.exit(130)
