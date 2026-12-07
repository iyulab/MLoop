#!/usr/bin/env python3
"""What the install walks need beside the tool itself; `published-walk.sh up` and `published-walk-windows.py up` call this.

    walk-extras.py <folder> <runtime identifier> [--lower] [--mcp <packed mloop-mcp .tgz>]

--lower  <folder>/lower: this tree packed as a version below the published one (mloop.<version>.nupkg and, where releases have a
         binary, the single-file binary), from which `mloop update` has something to do. VERSION holds the number.
--mcp    <folder>/mcp: the packed MCP server and its README; <folder>/node: Node 22 from nodejs.org, checked against the checksums
         published beside it.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = "https://nodejs.org/dist/latest-v22.x/"
BINARIES = ("linux-x64", "win-x64")  # the platforms a release has a binary for and a walk runs on


def lower(folder, rid):
    tree = next(line.split(">")[1].split("<")[0] for line in open(os.path.join(REPO, "Directory.Build.props"), encoding="utf-8") if "<Version>" in line)
    major, minor = tree.split(".")[:2]
    version = "%s.%d.0.9999" % (major, int(minor) - 1)
    print("== pack %s (a version below the published one)" % version)
    project = os.path.join(REPO, "tools", "MLoop.CLI")
    subprocess.run(["dotnet", "pack", project, "-c", "Release", "-p:Version=" + version, "-o", folder], check=True, stdout=subprocess.DEVNULL)
    if rid in BINARIES:
        with tempfile.TemporaryDirectory() as out:  # as release.yml builds it
            subprocess.run(["dotnet", "publish", os.path.join(project, "MLoop.CLI.csproj"), "-c", "Release", "-r", rid, "--no-self-contained",
                            "-p:PublishSingleFile=true", "-p:Version=" + version, "-o", out], check=True, stdout=subprocess.DEVNULL)
            extension = ".exe" if rid.startswith("win") else ""
            shutil.copy(os.path.join(out, "mloop" + extension), os.path.join(folder, "mloop" + extension))
    with open(os.path.join(folder, "VERSION"), "w") as f:
        f.write(version + "\n")


def node(folder, rid):
    sums = dict(reversed(line.split()) for line in urllib.request.urlopen(NODE + "SHASUMS256.txt").read().decode().splitlines())
    name = next(n for n in sums if n.endswith("-%s.%s" % (rid, "zip" if rid.startswith("win") else "tar.gz")))
    print("== %s" % name)
    with tempfile.TemporaryDirectory() as scratch:
        archive = os.path.join(scratch, name)
        urllib.request.urlretrieve(NODE + name, archive)
        with open(archive, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != sums[name]:
                raise SystemExit("the checksum of %s is not the published one" % name)
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(scratch)
        else:
            with tarfile.open(archive) as t:
                t.extractall(scratch, filter="tar") if hasattr(tarfile, "tar_filter") else t.extractall(scratch)
        shutil.move(os.path.join(scratch, name.replace(".tar.gz", "").replace(".zip", "")), folder)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("rid")
    p.add_argument("--lower", action="store_true")
    p.add_argument("--mcp")
    args = p.parse_args()
    os.makedirs(args.folder, exist_ok=True)
    if args.lower:
        os.makedirs(os.path.join(args.folder, "lower"))
        lower(os.path.join(args.folder, "lower"), args.rid)
    if args.mcp:
        mcp = os.path.join(args.folder, "mcp")
        os.makedirs(mcp)
        shutil.copy(args.mcp, os.path.join(mcp, "mloop-mcp.tgz"))
        with tarfile.open(args.mcp) as t, open(os.path.join(mcp, "README.md"), "wb") as f:
            f.write(t.extractfile("package/README.md").read())
        node(os.path.join(args.folder, "node"), args.rid)


if __name__ == "__main__":
    main()
