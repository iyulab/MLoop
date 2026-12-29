#!/usr/bin/env python3
"""What the install walks need beside the tool itself; `published-walk.sh up` and `published-walk-windows.py up` call this.

    walk-extras.py <folder> <runtime identifier> [--lower] [--mcp <packed mloop-mcp .tgz>]

--lower  <folder>/lower: this tree packed as a version below the published one (mloop.<version>.nupkg and, where releases have a
         binary, the single-file binary), from which `mloop update` has something to do. VERSION holds the number.
--mcp    <folder>/mcp: the packed MCP server and its README; <folder>/node: Node 22 from nodejs.org, checked against the checksums
         published beside it.
--honeai <folder>/honeai: what a reader of HoneAI's first-adoption example takes from the network once it is published, for a version that is
         not: `feed`, the packages the example names packed from that clone, and `HoneAI.git`, its last commit. `setup.sh` makes a
         container answer `git clone https://github.com/iyulab/HoneAI` and a package restore from them, so that the reader types the
         README's commands as they are; on Windows published-walk-windows.py does the same.
"""
import argparse
import hashlib
import os
import re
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


def honeai(folder, clone, feed):
    """`feed`: the folder of the packed mloop as the walk's machine sees it, offered beside the packages."""
    example = open(os.path.join(clone, "examples", "first-adoption", "first-adoption.csproj"), encoding="utf-8").read()
    version = re.search(r'"HoneAI\.Core" Version="([^"]+)"', example).group(1)
    print("== pack HoneAI %s" % version)
    for package in ("Abstractions", "Core"):
        subprocess.run(["dotnet", "pack", os.path.join(clone, "src", "HoneAI." + package), "-c", "Release", "-p:Version=" + version,
                        "-o", os.path.join(folder, "feed")], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "clone", "--quiet", "--bare", "--depth", "1", "file://" + os.path.abspath(clone), os.path.join(folder, "HoneAI.git")], check=True)
    if subprocess.run(["git", "-C", clone, "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        print("   (the clone has changes that are not committed: the packages have them, the repository the reader clones does not)")
    with open(os.path.join(folder, "setup.sh"), "w", newline="\n") as f:
        f.write("""set -e
git config --global --add safe.directory '*'
git config --global url.file:///extra/honeai/HoneAI.git.insteadOf https://github.com/iyulab/HoneAI
dotnet nuget add source /extra/honeai/feed --name honeai-walk > /dev/null
[ -z "$(ls %s 2>/dev/null)" ] || dotnet nuget add source %s --name mloop-walk > /dev/null
""" % (feed, feed))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("rid")
    p.add_argument("--lower", action="store_true")
    p.add_argument("--mcp")
    p.add_argument("--honeai")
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
    if args.honeai:
        os.makedirs(os.path.join(args.folder, "honeai"))
        honeai(os.path.join(args.folder, "honeai"), args.honeai, "/feed")


if __name__ == "__main__":
    main()
