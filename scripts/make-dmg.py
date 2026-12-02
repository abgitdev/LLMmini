#!/usr/bin/env python3
"""Make the installer disk image LLMmini-<version>.dmg from a built LLMmini.app.

The image holds LLMmini.app and an Applications link, so a person can drag the
app into /Applications. The version in the name is the app's own
CFBundleShortVersionString. The app's signature must verify before anything
is made; the finished image is checked with `hdiutil verify` and mounted
read-only once to verify the copied app's signature again. The script prints
the image's size and SHA-256.

It never signs, notarizes, installs, launches or uploads anything, and never
replaces an existing image. The staging folder and the check mount are removed
also when a step fails. Every asset of a GitHub Release must stay within the
in-app updater's per-asset limit (256 MiB), so a larger image is refused.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import tempfile
import uuid


BUNDLE_IDENTIFIER = "io.github.abgitdev.llmmini"
APP_NAME = "LLMmini.app"
VOLUME_NAME = "LLMmini"
# LLMiniUpdateHelper/UpdateTransaction.swift AppUpdateLimits.archive: the app
# rejects a release in which any asset is larger.
MAXIMUM_BYTES = 256 * 1024 * 1024
VERSION = re.compile(r"^[0-9]+(?:\.[0-9]+){0,2}$")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(arguments, timeout):
    result = subprocess.run(arguments, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{' '.join(arguments[:4])} failed ({result.returncode}): {detail}")
    return result.stdout


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def verify_signature(app):
    result = subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)],
                            capture_output=True, text=True, timeout=600)
    require(result.returncode == 0,
            f"Signature of {app} does not verify: {result.stderr.strip() or result.returncode}")


def read_app(app):
    require(app.is_dir() and not app.is_symlink() and app.suffix == ".app", f"Not an app bundle: {app}")
    info_path = app / "Contents/Info.plist"
    require(info_path.is_file() and not info_path.is_symlink(), f"Missing Info.plist: {app}")
    info = plistlib.loads(info_path.read_bytes())
    require(info.get("CFBundleIdentifier") == BUNDLE_IDENTIFIER,
            f"Expected bundle identifier {BUNDLE_IDENTIFIER}, found {info.get('CFBundleIdentifier')!r}")
    version = info.get("CFBundleShortVersionString")
    require(isinstance(version, str) and VERSION.match(version),
            f"CFBundleShortVersionString must be digits and dots: {version!r}")
    build = info.get("CFBundleVersion")
    require(isinstance(build, str) and build.isdecimal(), f"CFBundleVersion must be digits: {build!r}")
    return version, build


def attached_images(image):
    """Device entries of every attachment of this image file, including stale ones."""
    listing = plistlib.loads(subprocess.run(["hdiutil", "info", "-plist"], capture_output=True,
                                            check=True, timeout=120).stdout)
    target = os.path.realpath(image)
    devices = []
    for entry in listing.get("images", []):
        if os.path.realpath(entry.get("image-path", "")) == target:
            devices += [e["dev-entry"] for e in entry.get("system-entities", [])
                        if "dev-entry" in e and re.fullmatch(r"/dev/disk[0-9]+", e["dev-entry"])]
    return devices


def detach(image):
    for device in attached_images(image):
        if subprocess.run(["hdiutil", "detach", device, "-quiet"], capture_output=True, timeout=120).returncode:
            subprocess.run(["hdiutil", "detach", device, "-force", "-quiet"], capture_output=True, timeout=120)
    remaining = attached_images(image)
    require(not remaining, f"Could not detach {image}: {remaining}")


def check_mounted(volume, version, build):
    link = volume / "Applications"
    require(link.is_symlink() and os.readlink(link) == "/Applications", "Missing Applications link in the image")
    app = volume / APP_NAME
    require(read_app(app) == (version, build), "The app in the image has another version")
    verify_signature(app)


def check_image(image, work, version, build):
    run(["hdiutil", "verify", "-quiet", str(image)], timeout=1800)
    mount = work / "mount"
    mount.mkdir()
    try:
        run(["hdiutil", "attach", "-readonly", "-nobrowse", "-noautoopen", "-noverify",
             "-mountpoint", str(mount), "-quiet", str(image)], timeout=600)
        check_mounted(mount, version, build)
    finally:
        detach(image)


def make_dmg(app, output_dir=None, work_root=None):
    app = Path(os.path.abspath(app))
    version, build = read_app(app)
    verify_signature(app)
    output_dir = Path(os.path.abspath(output_dir or app.parent))
    require(output_dir.is_dir(), f"Output folder does not exist: {output_dir}")
    require(not output_dir.is_relative_to(app), "Output folder must be outside the app")
    destination = output_dir / f"LLMmini-{version}.dmg"
    require(not os.path.lexists(destination), f"Refusing to replace {destination}")
    partial = output_dir / f".LLMmini-{version}-{uuid.uuid4().hex}.dmg"
    work = Path(tempfile.mkdtemp(prefix="llmmini-dmg-", dir=work_root))
    try:
        stage = work / "stage"
        stage.mkdir()
        run(["ditto", "--noqtn", str(app), str(stage / APP_NAME)], timeout=1800)
        os.symlink("/Applications", stage / "Applications")
        verify_signature(stage / APP_NAME)
        run(["nice", "-n", "20", "hdiutil", "create", "-quiet", "-volname", VOLUME_NAME,
             "-srcfolder", str(stage), "-ov", "-format", "UDZO", "-fs", "HFS+", str(partial)], timeout=3600)
        size = partial.stat().st_size
        require(0 < size <= MAXIMUM_BYTES,
                f"Image is {size} bytes; the updater refuses a release with an asset over {MAXIMUM_BYTES}")
        check_image(partial, work, version, build)
        try:
            # A hard link never replaces an image that appeared meanwhile.
            os.link(partial, destination)
        except FileExistsError:
            raise RuntimeError(f"Refusing to replace {destination}") from None
    finally:
        # A mount that cannot be detached raises here, before anything under it is removed.
        detach(partial)
        if os.path.lexists(partial):
            partial.unlink()
        shutil.rmtree(work)
    return {"dmg": str(destination), "version": version, "build": build,
            "bytes": destination.stat().st_size, "sha256": sha256(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("app", type=Path, help="Built LLMmini.app, e.g. .local/builds/Release1/LLMmini.app")
    parser.add_argument("--output-dir", type=Path,
                        help="Existing folder for the image (default: the folder that holds the app)")
    args = parser.parse_args()
    try:
        receipt = make_dmg(args.app, args.output_dir)
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"make-dmg: {error}\n")
    print(json.dumps(receipt, indent=2), flush=True)
    print(f"SHA-256  {receipt['sha256']}  {Path(receipt['dmg']).name}", flush=True)


if __name__ == "__main__":
    main()
