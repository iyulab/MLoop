#!/usr/bin/env python3
"""Is every change a program would notice, since the last published version, in the release notes?

The answers of `--json` and of the HTTP API are recorded as shapes (field path and JSON kind per request) in two files the test
suites keep true. This compares them with the same files at the last release tag: a field that is gone or of another kind, and a
request that is gone or answered with another status, has to be named in the section "### Breaking for readers" of CHANGELOG.md above that
release. A new field or request needs nothing (docs/AI-AGENTS.md, "What a program can rely on").

    reader-changes.py [--since v<version>]      default: the highest release tag that is not of a later minor version than the tree
    reader-changes.py --self-test

Exit status: 0 = every such change is listed, 1 = one is not, 2 = nothing to compare with (a check that compared nothing is no pass).
"""
import argparse
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINES = ("tests/MLoop.API.Tests/WireShapes.baseline.txt", "tests/MLoop.Tests/Documentation/CliJsonShapes.baseline.txt")
SECTION = "### Breaking for readers"


def parse(text):
    """{scenario: (request, outcome, {path: kinds})}"""
    scenarios, fields = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            scenario, _, rest = line[3:].partition(" | ")
            request, _, outcome = rest.rpartition(" -> ")
            fields = {}
            scenarios[scenario] = (request, outcome.split(" (")[0], fields)
        elif line.strip():
            path, _, kinds = line.partition(": ")
            fields[path] = kinds
    return scenarios


def changes(before, after):
    """(what the release notes have to name, in words) for each change a reader of `before` would notice."""
    for scenario, (request, outcome, fields) in before.items():
        if scenario not in after:
            yield request, "%s (%s) is no longer recorded" % (request, scenario)
            continue
        now_request, now_outcome, now_fields = after[scenario]
        if (now_request, now_outcome) != (request, outcome):
            yield request, "%s -> %s is now %s -> %s" % (request, outcome, now_request, now_outcome)
        for path, kinds in fields.items():
            name = path.split(".")[-1].replace("[]", "")
            if path not in now_fields:
                yield name, "%s: %s is gone" % (request, path)
            elif now_fields[path] != kinds:
                yield name, "%s: %s was %s and is %s" % (request, path, kinds, now_fields[path])


def notes_since(changelog, version):
    """The text of the sections for readers above the heading of `version`."""
    above, found, _ = changelog.partition("\n## [%s]" % version)
    if not found:
        sys.exit("CHANGELOG.md has no section for %s" % version)
    return "\n".join(part.split("\n## ")[0].split("\n### ")[0] for part in above.split("\n" + SECTION)[1:])


def unlisted(before, after, notes):
    named = set(re.findall(r"`([^`]+)`", notes))
    return sorted({words for name, words in changes(before, after) if name not in named})


def git(*args):
    return subprocess.run(["git", "-C", REPO] + list(args), capture_output=True, text=True, encoding="utf-8")


def last_release():
    tree = re.search(r"<Version>(.*?)</Version>", open(os.path.join(REPO, "Directory.Build.props"), encoding="utf-8").read()).group(1)
    tags = [tuple(map(int, m.groups())) for m in (re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", t) for t in git("tag").stdout.split()) if m]
    tags = [t for t in tags if t[:2] <= tuple(map(int, tree.split(".")[:2]))]
    return "v%d.%d.%d" % max(tags) if tags else None


def self_test():
    before = parse("## a | list -> exit 0\n$: object\n$.id: string\n$.rows[].score: number\n## b | POST /x -> 200\n$: object\n")
    same = parse("## a | list -> exit 0\n$: object\n$.id: string\n$.new: string\n$.rows[].score: number\n## b | POST /x -> 200\n$: object\n")
    other = parse("## a | list -> exit 0\n$: object\n$.id: number\n## b | POST /x -> 400\n$: object\n")
    assert unlisted(before, same, "") == []
    assert len(unlisted(before, other, "")) == 3
    log = "# Changelog\n\n## [Unreleased]\n\n### Added\n\n- `id`\n\n%s\n\n- `score` is `points`.\n- `POST /x` is refused.\n\n### Fixed\n\n- `id`\n\n## [1.0.0]\n\n%s\n\n- `id`\n" % (SECTION, SECTION)
    assert [w.split(":")[1].split()[0] for w in unlisted(before, other, notes_since(log, "1.0.0"))] == ["$.id"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--since")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        print("self-test passed")
        return 0
    tag = args.since or last_release()
    if tag is None:
        print("no release tag to compare with (a shallow checkout has none)", file=sys.stderr)
        return 2
    notes = notes_since(open(os.path.join(REPO, "CHANGELOG.md"), encoding="utf-8").read(), tag[1:])
    missing, compared = [], 0
    for path in BASELINES:
        old = git("show", "%s:%s" % (tag, path))
        if old.returncode != 0 or not parse(old.stdout):
            print("%s has no %s" % (tag, path), file=sys.stderr)
            return 2
        before = parse(old.stdout)
        compared += sum(len(fields) for _, _, fields in before.values())
        missing += unlisted(before, parse(open(os.path.join(REPO, path), encoding="utf-8").read()), notes)
    for words in missing:
        print("not in \"%s\" of CHANGELOG.md: %s" % (SECTION[4:], words))
    print("%d recorded fields of %s compared, %d unlisted change(s)" % (compared, tag, len(missing)))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
