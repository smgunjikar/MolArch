
from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import shutil
import tempfile
import time
import uuid

import numpy as np

from PIL import Image


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def unique_run_id():

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    token = uuid.uuid4().hex[:8]

    return f"{timestamp}_{token}"


def validate_pixels(
    pixels,
    expected_size=None
):

    pixels = np.asarray(pixels)

    if pixels.ndim != 3:

        raise ValueError(
            f"Invalid image dimensions: {pixels.shape}"
        )

    if pixels.shape[2] not in (3, 4):

        raise ValueError(
            "Expected RGB or RGBA pixels"
        )

    if pixels.dtype != np.uint8:

        raise TypeError(
            f"Expected uint8 pixels, got {pixels.dtype}"
        )

    height, width = pixels.shape[:2]

    if expected_size is not None:

        if (width, height) != tuple(expected_size):

            raise ValueError(
                f"Unexpected image size: "
                f"{width} x {height}"
            )

    rgb = pixels[:, :, :3]

    if not np.isfinite(rgb).all():

        raise ValueError(
            "Image contains non-finite pixels"
        )

    pixel_range = int(rgb.max()) - int(rgb.min())

    if pixel_range < 10:

        raise RuntimeError(
            "Rendered image appears blank"
        )

    background = rgb[0, 0].astype(np.int16)

    difference = np.abs(
        rgb.astype(np.int16) - background
    )

    foreground = np.any(
        difference > 20,
        axis=2
    )

    foreground_fraction = float(
        foreground.mean()
    )

    if foreground_fraction < 0.001:

        raise RuntimeError(
            "Insufficient visible foreground content"
        )

    return {
        "width": int(width),
        "height": int(height),
        "channels": int(pixels.shape[2]),
        "dtype": str(pixels.dtype),
        "pixel_range": pixel_range,
        "foreground_fraction": foreground_fraction
    }


def verify_image(
    path,
    expected_size,
    expected_format,
    expected_dpi=None,
    expected_compression=None
):

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(path)

    if path.stat().st_size <= 0:

        raise RuntimeError(
            f"Empty image: {path}"
        )

    with Image.open(path) as image:

        image.verify()

    with Image.open(path) as image:

        image.load()

        size = [
            int(v) for v in image.size
        ]

        dpi = [
            float(v)
            for v in image.info.get("dpi", ())
        ]

        compression = image.info.get(
            "compression"
        )

        image_format = image.format

        if tuple(size) != tuple(expected_size):

            raise RuntimeError(
                f"Image size mismatch: {size}"
            )

        if image_format != expected_format:

            raise RuntimeError(
                f"Unexpected format: {image_format}"
            )

        if expected_dpi is not None:

            if (
                len(dpi) != 2
                or any(
                    abs(v - expected_dpi) > 0.1
                    for v in dpi
                )
            ):

                raise RuntimeError(
                    f"Invalid DPI: {dpi}"
                )

        if expected_compression is not None:

            if compression != expected_compression:

                raise RuntimeError(
                    f"Unexpected compression: "
                    f"{compression}"
                )

    return {
        "path": str(path),
        "format": image_format,
        "dimensions": size,
        "dpi": dpi,
        "compression": compression,
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path)
    }


def publish_file(
    source,
    destination,
    attempts=3
):

    source = Path(source)
    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if destination.exists():

        raise FileExistsError(
            f"Refusing to overwrite: {destination}"
        )

    source_hash = sha256_file(source)

    last_error = None

    for attempt in range(1, attempts + 1):

        partial = destination.with_name(
            destination.name
            + f".{uuid.uuid4().hex}.partial"
        )

        try:

            shutil.copyfile(
                source,
                partial
            )

            if sha256_file(partial) != source_hash:

                raise RuntimeError(
                    "Copied file checksum mismatch"
                )

            if destination.exists():

                raise FileExistsError(destination)

            partial.rename(destination)

            return destination

        except OSError as exc:

            last_error = exc

            print(
                f"[WARNING] Publish attempt "
                f"{attempt}/{attempts}: {exc}"
            )

            if attempt < attempts:

                time.sleep(attempt)

        finally:

            if partial.exists():

                try:

                    partial.unlink()

                except OSError:

                    pass

    raise OSError(
        f"Unable to publish {destination}"
    ) from last_error


def capture_plotter(
    plotter,
    expected_size=(4800, 3600)
):

    print("[RUNNING] VTK scene rendering")

    plotter.show(
        auto_close=False
    )

    print("[RUNNING] In-memory pixel capture")

    pixels = plotter.screenshot(
        filename=None,
        return_img=True,
        transparent_background=False
    )

    pixels = np.asarray(
        pixels
    ).copy()

    report = validate_pixels(
        pixels,
        expected_size=expected_size
    )

    print("[PASS] In-memory image capture")

    return pixels, report


def export_image_bundle(
    pixels,
    output_dir,
    basename,
    dpi=600
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    pixel_report = validate_pixels(
        pixels
    )

    expected_size = (
        pixel_report["width"],
        pixel_report["height"]
    )

    run_id = unique_run_id()

    filename = f"{basename}_{run_id}"

    # Keep the local staging files available
    # if publishing to OneDrive fails.

    staging = Path(
        tempfile.mkdtemp(
            prefix="molarch_v3_"
        )
    )

    print(f"[INFO] Local staging: {staging}")

    local_png = staging / f"{filename}.png"

    local_tiff = staging / f"{filename}.tiff"

    try:

        image = Image.fromarray(
            pixels
        ).convert("RGB")

        print("[RUNNING] Local PNG encoding")

        image.save(
            local_png,
            format="PNG",
            dpi=(dpi, dpi)
        )

        print("[RUNNING] Local TIFF encoding")

        image.save(
            local_tiff,
            format="TIFF",
            compression="tiff_lzw",
            dpi=(dpi, dpi)
        )

        png_report = verify_image(
            local_png,
            expected_size=expected_size,
            expected_format="PNG",
            expected_dpi=dpi
        )

        tiff_report = verify_image(
            local_tiff,
            expected_size=expected_size,
            expected_format="TIFF",
            expected_dpi=dpi,
            expected_compression="tiff_lzw"
        )

        print("[PASS] Local image validation")

        # PNG and LZW TIFF are lossless.
        # Their decoded RGB pixels should agree.

        with Image.open(local_png) as png_image:

            png_pixels = np.asarray(
                png_image.convert("RGB")
            )

        with Image.open(local_tiff) as tiff_image:

            tiff_pixels = np.asarray(
                tiff_image.convert("RGB")
            )

        if not np.array_equal(
            png_pixels,
            tiff_pixels
        ):

            raise RuntimeError(
                "PNG/TIFF pixel mismatch"
            )

        print("[PASS] PNG/TIFF pixel equivalence")

        final_png = publish_file(
            local_png,
            output_dir / local_png.name
        )

        final_tiff = publish_file(
            local_tiff,
            output_dir / local_tiff.name
        )

        png_report["path"] = str(final_png)

        tiff_report["path"] = str(final_tiff)

        result = {
            "status": "PASS_IMAGE_EXPORT",
            "run_id": run_id,
            "pixels": pixel_report,
            "png": png_report,
            "tiff": tiff_report,
            "pixel_equivalence": True,
            "unique_filenames": True
        }

        print("[PASS] Project image publication")

    except Exception:

        print(
            "[ERROR] Staging files retained at:"
        )

        print(staging)

        raise

    else:

        shutil.rmtree(
            staging,
            ignore_errors=True
        )

    return result


def write_json_report(path, report):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    text = json.dumps(
        report,
        indent=2,
        allow_nan=False
    )

    temporary = path.with_name(
        path.name
        + f".{uuid.uuid4().hex}.partial"
    )

    try:

        temporary.write_text(
            text,
            encoding="utf-8"
        )

        temporary.replace(path)

    finally:

        if temporary.exists():

            temporary.unlink()
