#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read and update the Markdown issue tracker. Writes are dry runs until --apply."""

import argparse
import difflib
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STATES = ("opened", "closed")
MILESTONE_STATES = ("active", "closed")
PRIORITY_TAGS = ("SS", "P0", "P1", "P2", "P3")
PRIORITY_TAG = re.compile(r"\[(SS|P[0-3])\]\s+(\S.*)")
STATUS_LABELS = {f"status::{name}" for name in ("triage", "ready", "blocked", "in-progress", "review")}
LABELS = STATUS_LABELS | {
    "priority::showstopper", "priority::P0", "priority::P1", "priority::P2", "priority::P3",
    "decision::lead", "decision::maintainer",
    "type::bug", "type::cleanup", "type::design", "type::docs", "type::feature", "type::perf", "type::test",
    "lib::shared", "lib::geometry", "lib::proj", "lib::raster",
    "impl::frontier", "impl::strong_high", "impl::strong_medium", "impl::middle",
    "impl::middle_fast", "impl::lightweight",
    "area:ci", "area:docs-site", "area:tools", "area:spatial-cudf", "area:proj-core", "area:proj-cuda",
    "area:proj-python", "area:proj-usd", "area:raster-codecs", "area:raster-io", "area:raster-processing",
    "area:raster-python", "area:raster-runtime", "area:raster-sentinel2",
}
COMMIT = r"[0-9a-f]{40}"
LANE_BRANCH = re.compile(r"^(?:refs/heads/|refs/remotes/[^/]+/)agent/([1-9][0-9]*)-\S+$")


class Refusal(Exception):
    """A tracker operation cannot proceed."""


def iso_time(value):
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def identifier(value):
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise argparse.ArgumentTypeError("expected a positive integer ID")
    return int(value)


def path_for(directory, number):
    return directory / f"{number:04}.md"


def read_records(directory):
    records = {}
    for path in sorted(directory.glob("*.md")):
        if re.fullmatch(r"[0-9]+", path.stem) is None:
            continue
        number = int(path.stem)
        if not number or path != path_for(directory, number):
            raise Refusal(f"{path}: invalid Markdown record filename")
        text = path.read_text(encoding="utf-8")
        opening, start, rest = text.partition("\n")
        front, end, body = rest.partition("\n---\n")
        if opening != "---" or not start or not end:
            raise Refusal(f"{path}: missing front matter")
        fields = {}
        try:
            for line in front.split("\n"):
                name, value = line.split(":", 1)
                if not re.fullmatch(r"[a-z_]+", name) or name in fields:
                    raise ValueError(f"invalid or repeated field {name!r}")
                fields[name] = json.loads(value)
        except ValueError as error:
            raise Refusal(f"{path}: invalid front matter ({error})") from error
        records[number] = fields, body
    return records


def write_record(directory, number, record, args, previous=None):
    path = path_for(directory, number)
    fields, body = record
    front = "\n".join(f"{name}: {json.dumps(value, ensure_ascii=False)}" for name, value in fields.items())
    text = f"---\n{front}\n---\n{body}"
    if args.apply:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temp:
            temporary = Path(temp.name)
            try:
                temp.write(text)
                temp.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if args.cmd != "sync":
            print(path)
    else:
        if previous is not None and previous != body:
            old_name, new_name = f"{path.name} current", f"{path.name} new"
            for line in difflib.unified_diff(previous.splitlines(True), body.splitlines(True), old_name, new_name):
                print(line, end="" if line.endswith("\n") else "\n\\ No newline at end of file\n")
        print(f"WRITE {path}")
        print(text, end="" if text.endswith("\n") else "\n")
        print("(dry run; pass --apply to write)")


@contextmanager
def tracker_lock(directory, apply):
    if not apply:
        yield
        return
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def one_line(value):
    return isinstance(value, str) and bool(value.strip()) and not re.search(r"[\r\n]", value)


def string_list(value):
    return isinstance(value, list) and all(one_line(item) for item in value)


def positive_id(value):
    return type(value) is int and value > 0


def issue_records(directory):
    records = read_records(directory)
    for number, (fields, _) in records.items():
        if (not one_line(fields.get("title")) or fields.get("state") not in STATES
                or not string_list(fields.get("labels"))
                or (fields.get("milestone") is not None and not positive_id(fields["milestone"]))
                or any(fields.get(key) is not None and not one_line(fields[key]) for key in ("assignee", "review"))):
            raise Refusal(f"#{number}: invalid issue front matter")
        for kind in ("blocked_by", "relates_to"):
            targets = fields.get(kind, [])
            if (not isinstance(targets, list)
                    or any(not positive_id(target) or target == number or target not in records for target in targets)):
                raise Refusal(f"#{number}: invalid {kind} issue link")
    return records


def split_tag(title):
    match = PRIORITY_TAG.fullmatch(title.strip())
    return (match[1], match[2]) if match else (None, title.strip())


def milestone_records(directory):
    records = read_records(directory / "milestones")
    for number, (fields, _) in records.items():
        if not one_line(fields.get("title")) or fields.get("state") not in MILESTONE_STATES:
            raise Refusal(f"milestone {number}: invalid front matter")
    return records


def resolve_milestone(name, records, active=False):
    name = name.strip()
    found = [
        number for number, (fields, _) in records.items()
        if split_tag(fields["title"])[1] == split_tag(name)[1] or (name.isdigit() and number == int(name))
    ]
    exact = [number for number in found if records[number][0]["title"] == name]
    candidates = exact or found
    if not candidates:
        raise Refusal(f"milestone not found: {name}")
    if len(candidates) != 1:
        raise Refusal(f"milestone {name!r} is ambiguous")
    number = candidates[0]
    if active and records[number][0]["state"] != "active":
        raise Refusal(f"milestone {number} {records[number][0]['title']!r} is closed")
    return number


def body_text(args):
    return args.body_file.read_text(encoding="utf-8") if args.body_file else args.body or ""


def label_names(values):
    return list(dict.fromkeys(name.strip() for value in values for name in value.split(",") if name.strip()))


def label_scope(label):
    scope, separator, _ = label.partition("::")
    return scope if separator else None


def scoped_label_changes(current, added, removed, directory):
    allowed = LABELS
    registry = directory / "labels.json"
    if registry.exists():
        extra = json.loads(registry.read_text(encoding="utf-8"))
        if not string_list(extra):
            raise Refusal(f"{registry}: expected a JSON array of label names")
        allowed = allowed | set(extra)
    for label in added:
        scope = label_scope(label)
        if scope in ("status", "impl") and label not in LABELS:
            raise Refusal(f"{label!r} is not a recognized {scope}:: label")
        if label not in allowed:
            raise Refusal(f"{label!r} is not a tracker label")
    scopes = [label_scope(label) for label in added if label_scope(label)]
    if len(set(scopes)) != len(scopes):
        raise Refusal("one value per scoped label is allowed")
    remaining = [label for label in current if label not in removed and label_scope(label) not in scopes]
    return list(dict.fromkeys(remaining + added))


def check_backlog(fields, milestones):
    priorities = [label for label in fields["labels"] if label.startswith("priority::")]
    number = fields.get("milestone")
    tag = split_tag(milestones[number][0]["title"])[0] if number is not None else None
    if tag != "P3" and "priority::P3" in priorities:
        raise Refusal("a priority::P3 issue belongs in the milestone tagged [P3]")
    if tag == "P3" and any(label != "priority::P3" for label in priorities):
        raise Refusal("the milestone tagged [P3] holds only priority::P3 issues")


def git_read(directory, *args):
    folder = directory
    while not folder.exists():
        folder = folder.parent
    result = subprocess.run(
        ["git", "-C", str(folder), *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if result.returncode and "not a git repository" not in result.stderr and args[0] != "config":
        raise Refusal(f"cannot read Git tracker context: {result.stderr.strip()}")
    return result.stdout


def note_records(directory):
    notes = read_records(directory)
    for number, (fields, _) in notes.items():
        kind, commit = fields.get("kind"), fields.get("commit")
        if (not one_line(fields.get("author")) or not one_line(fields.get("created_at"))
                or not isinstance(fields.get("system", False), bool)
                or (kind, commit) != (None, None) and (
                    kind not in ("result", "review") or not isinstance(commit, str)
                    or re.fullmatch(COMMIT, commit) is None)):
            raise Refusal(f"{path_for(directory, number)}: invalid note front matter")
        try:
            iso_time(fields["created_at"])
        except ValueError as error:
            raise Refusal(f"{path_for(directory, number)}: invalid note timestamp") from error
    return notes


def show_notes(args, directory):
    ordered = [(iso_time(fields["created_at"]), number, fields, body)
               for number, (fields, body) in note_records(directory).items()]
    for moment, number, fields, body in sorted(ordered):
        if fields.get("system") and not args.system:
            continue
        if args.author is not None and fields["author"] != args.author:
            continue
        if args.since is not None and moment < args.since:
            continue
        tag = f" [{fields['kind']} {fields['commit']}]" if fields.get("kind") else ""
        print(f"#{number} {fields['author']} {fields['created_at']}{tag}\n{body.rstrip()}\n")


def add_note(args, directory):
    body = body_text(args)
    if not body.strip():
        raise Refusal("note body is empty")
    if bool(args.kind) != bool(args.commit):
        raise Refusal("result and review notes require both --kind and --commit")
    if args.commit and re.fullmatch(COMMIT, args.commit) is None:
        raise Refusal("--commit must be a full 40-character lowercase Git SHA")
    if args.kind == "review":
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        reviewed = re.fullmatch(rf"Reviewed range: {COMMIT}\.\.({COMMIT})", lines[0])
        if not reviewed or len(lines) < 2 or re.fullmatch(r"Verdict: (clean|findings)", lines[1]) is None:
            raise Refusal("review body must open with a full Reviewed range and a clean or findings Verdict")
        if reviewed[1] != args.commit:
            raise Refusal("note identifies a different commit than --commit")
    elif args.commit:
        declared_commits = set(re.findall(rf"^Commit: ({COMMIT})\s*$", body, re.MULTILINE))
        if declared_commits and declared_commits != {args.commit}:
            raise Refusal("note identifies a different commit than --commit")
    author = args.author
    if author is None:
        author = git_read(directory, "config", "--get", "user.name").strip() or "local"
    if not one_line(author):
        raise Refusal("--author must be one nonempty line")
    notes = note_records(directory)
    duplicate = next((
        number for number, (fields, prior) in notes.items()
        if args.commit and fields.get("commit") == args.commit and prior.strip() == body.strip()
    ), None)
    if duplicate is not None:
        raise Refusal(f"duplicate note body for this commit (note #{duplicate})")
    created = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    fields = {"author": author, "created_at": created, "system": False}
    if args.kind:
        fields.update(kind=args.kind, commit=args.commit)
    write_record(directory, max(notes, default=0) + 1, (fields, body), args)


def add_link(args, directory, issues):
    blocked, related = args.blocked_by, args.relates_to
    target = blocked or related
    if target == args.iid or target not in issues:
        raise Refusal(f"invalid target issue #{target}")
    fields, body = issues[args.iid]
    other, _ = issues[target]
    existing = set()
    if target in fields.get("blocked_by", []):
        existing.add("blocked_by")
    if args.iid in other.get("blocked_by", []):
        existing.add("blocks")
    if target in fields.get("relates_to", []) or args.iid in other.get("relates_to", []):
        existing.add("relates_to")
    kind = "blocked_by" if blocked else "relates_to"
    mismatched = existing - {kind}
    if mismatched:
        raise Refusal(f"#{args.iid} already has a {', '.join(sorted(mismatched))} link to #{target}")
    if kind in existing:
        print(f"#{args.iid} already has a {kind} link to #{target}; nothing to write")
        return
    if related and target < args.iid:
        issue, target, fields, body = target, args.iid, other, issues[target][1]
    else:
        issue = args.iid
    fields = {**fields, kind: sorted([*fields.get(kind, []), target])}
    write_record(directory, issue, (fields, body), args)


def derive_status(fields, issues, lane_branch, current):
    if fields["state"] == "closed":
        return None, "closed"
    if current == "status::triage":
        return current, ""
    if review := fields.get("review"):
        return "status::review", f"open review {review}"
    blockers = fields.get("blocked_by", [])
    open_blockers = [number for number in blockers if issues[number][0]["state"] == "opened"]
    if open_blockers:
        return "status::blocked", "blocked by " + ", ".join(f"#{number}" for number in open_blockers)
    if lane_branch or fields.get("assignee"):
        return "status::in-progress", "active branch or assignee"
    if current is None:
        return "status::triage", "no status label"
    if current == "status::blocked" and not blockers:
        return current, ""
    return "status::ready", "no open review, blocker, branch or assignee"


def sync(args, directory, issues):
    if not issues:
        if args.apply:
            print("0 change(s) written")
        return
    branches = git_read(directory, "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes")
    lanes = {int(match[1]) for branch in branches.splitlines() if (match := LANE_BRANCH.fullmatch(branch))}
    changes = []
    for number, (fields, body) in sorted(issues.items(), reverse=True):
        stale = [label for label in fields["labels"] if label.startswith("status::")]
        if fields["state"] == "opened" and (len(stale) > 1 or set(stale) - STATUS_LABELS):
            raise Refusal(f"#{number} has unrecognized status labels {stale}; nothing changed")
        current = stale[0] if stale else None
        status, reason = derive_status(fields, issues, number in lanes, current)
        desired = [status] if status else []
        if desired != stale:
            updated = [label for label in fields["labels"] if label not in stale] + desired
            changes.append((number, ({**fields, "labels": updated}, body), stale, status, reason))
    for number, record, stale, status, reason in changes:
        print(f"#{number}: {', '.join(stale) or 'no status'} -> {status or 'no status'} ({reason})")
        if args.apply:
            write_record(directory, number, record, args)
    if args.apply:
        print(f"{len(changes)} change(s) written")
    elif changes:
        print(f"{len(changes)} change(s) (dry run; pass --apply to write)")


def update_issue(args, directory, fields, body, milestones):
    stale = [label for label in fields["labels"] if args.close and label.startswith("status::")]
    labels = scoped_label_changes(
        fields["labels"], label_names(args.add_label), label_names(args.remove_label) + stale, directory,
    )
    updated = {**fields, "labels": labels}
    for key in ("title", "assignee", "review"):
        value = getattr(args, key)
        if value is not None:
            if not one_line(value):
                raise Refusal(f"--{key} must be one nonempty line")
            updated[key] = None if key != "title" and value.lower() == "none" else value
    if args.milestone is not None:
        updated["milestone"] = (
            None if args.milestone.lower() == "none" else resolve_milestone(args.milestone, milestones, active=True)
        )
    if args.close:
        updated["state"] = "closed"
        if updated.get("review"):
            updated["review"] = None
        updated["labels"] = [label for label in labels if not label.startswith("status::")]
    if args.reopen:
        updated["state"] = "opened"
    if args.milestone is not None or any(
            label.startswith("priority::") for label in label_names(args.add_label + args.remove_label)):
        check_backlog(updated, milestones)
    description = args.body_file.read_text(encoding="utf-8") if args.body_file else body
    write_record(directory, args.iid, (updated, description), args, previous=body)


def list_issues(args, issues, milestones):
    milestone = args.milestone
    labels = set(label_names(args.label))
    if milestone is not None and milestone not in ("Any", "None"):
        milestone = resolve_milestone(milestone, milestones)
    for number, (fields, body) in sorted(issues.items(), reverse=True):
        if args.state != "all" and fields["state"] != args.state:
            continue
        if not labels.issubset(fields["labels"]):
            continue
        if args.search and args.search.casefold() not in (fields["title"] + "\n" + body).casefold():
            continue
        held = fields.get("milestone")
        if (milestone == "Any" and held is None or milestone == "None" and held is not None
                or isinstance(milestone, int) and held != milestone):
            continue
        print(f"#{number:<5} {fields['state']:<7} {fields['title']}  [{', '.join(fields['labels'])}]")


def milestone_command(args, directory, milestones):
    milestone_directory = directory / "milestones"
    if args.cmd == "milestones":
        def order(item):
            number, (fields, _) = item
            tag, title = split_tag(fields["title"])
            return PRIORITY_TAGS.index(tag) if tag else len(PRIORITY_TAGS), title.casefold(), title, number

        for number, (fields, _) in sorted(milestones.items(), key=order):
            if fields["state"] == args.state or args.state == "all":
                tag, title = split_tag(fields["title"])
                closed = "  (closed)" if fields["state"] == "closed" else ""
                print(f"{number:<8} {tag or '-':<3} {title}{closed}")
        return
    if args.cmd == "milestone-create":
        if not one_line(args.title) or re.fullmatch(r"\[(SS|P[0-3])\]", args.title.strip()):
            raise Refusal("milestone title must be one nonempty line with a name")
        title = split_tag(args.title)[1]
        if any(split_tag(fields["title"])[1] == title for fields, _ in milestones.values()):
            raise Refusal(f"milestone {title!r} already exists")
        number = max(milestones, default=0) + 1
        record = ({"title": args.title, "state": "active"}, args.description)
        write_record(milestone_directory, number, record, args)
        return
    number = resolve_milestone(args.milestone, milestones)
    fields, body = milestones[number]
    if args.cmd == "milestone-update":
        tag, title = split_tag(fields["title"])
        if args.title is not None:
            if not one_line(args.title):
                raise Refusal("--title must be one nonempty line")
            selected, title = split_tag(args.title)
            if selected and args.priority and selected != args.priority:
                raise Refusal("the priority tag in --title conflicts with --priority")
            tag = selected or tag
        tag = args.priority or tag
        if any(other != number and split_tag(item["title"])[1] == title
               for other, (item, _) in milestones.items()):
            raise Refusal(f"milestone {title!r} already exists")
        updated = {**fields, "title": f"[{tag}] {title}" if tag else title}
        if args.close:
            updated["state"] = "closed"
        if args.reopen:
            updated["state"] = "active"
        description = args.description_file.read_text(encoding="utf-8") if args.description_file else body
        if (updated, description) == (fields, body):
            print(f"milestone {number} {fields['title']!r}: no change")
            return
        write_record(milestone_directory, number, (updated, description), args, previous=body)
        return
    if args.raw:
        sys.stdout.write(body)
    else:
        print(f"{number} {fields['title']} ({fields['state']})\n"
              f"{path_for(directory / 'milestones', number)}\n\n{body}")


def run(args):
    directory = args.directory
    if args.cmd.startswith("milestone"):
        milestone_command(args, directory, milestone_records(directory))
        return
    issues = issue_records(directory)
    if args.cmd == "sync":
        sync(args, directory, issues)
        return
    if args.cmd in ("list", "view", "create", "update"):
        milestones = milestone_records(directory)
        for number, (fields, _) in issues.items():
            if fields.get("milestone") is not None and fields["milestone"] not in milestones:
                raise Refusal(f"#{number} names missing milestone {fields['milestone']}")
    if args.cmd == "list":
        list_issues(args, issues, milestones)
        return
    if args.cmd == "create":
        if not one_line(args.title):
            raise Refusal("--title must be one nonempty line")
        milestone = resolve_milestone(args.milestone, milestones, active=True) if args.milestone else None
        fields = {
            "title": args.title, "state": "opened",
            "labels": scoped_label_changes([], label_names(args.label), [], directory), "milestone": milestone,
        }
        check_backlog(fields, milestones)
        write_record(directory, max(issues, default=0) + 1, (fields, body_text(args)), args)
        return
    if args.iid not in issues:
        raise Refusal(f"issue #{args.iid} does not exist")
    fields, body = issues[args.iid]
    notes = directory / "notes" / f"{args.iid:04}"
    if args.cmd == "view":
        if args.raw:
            sys.stdout.write(body)
            return
        milestone = milestones[fields["milestone"]][0]["title"] if fields.get("milestone") else "none"
        print(f"#{args.iid} {fields['title']} ({fields['state']})\nlabels: {', '.join(fields['labels'])}\n"
              f"milestone: {milestone}\n{path_for(directory, args.iid)}\n\n{body}")
    elif args.cmd == "notes":
        show_notes(args, notes)
    elif args.cmd == "note":
        add_note(args, notes)
    elif args.cmd == "update":
        update_issue(args, directory, fields, body, milestones)
    elif args.cmd == "link":
        add_link(args, directory, issues)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / ".planning" / "issues")
    commands = parser.add_subparsers(dest="cmd", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("--state", choices=(*STATES, "all"), default="opened")
    listing.add_argument("--label", action="append", default=[])
    listing.add_argument("--search")
    listing.add_argument("--milestone")

    view = commands.add_parser("view")
    view.add_argument("iid", type=identifier)
    view.add_argument("--raw", action="store_true")

    notes = commands.add_parser("notes")
    notes.add_argument("iid", type=identifier)
    notes.add_argument("--system", action="store_true")
    notes.add_argument("--since", type=iso_time)
    notes.add_argument("--author")

    create = commands.add_parser("create")
    create.add_argument("--title", required=True)
    create.add_argument("--label", action="append", default=[])
    create.add_argument("--milestone")

    note = commands.add_parser("note")
    note.add_argument("iid", type=identifier)
    note.add_argument("--kind", choices=("result", "review"))
    note.add_argument("--commit")
    note.add_argument("--author")
    for command in (create, note):
        body = command.add_mutually_exclusive_group()
        body.add_argument("--body")
        body.add_argument("--body-file", type=Path)
        command.add_argument("--apply", action="store_true")

    update = commands.add_parser("update")
    update.add_argument("iid", type=identifier)
    update.add_argument("--title")
    update.add_argument("--body-file", type=Path)
    update.add_argument("--add-label", action="append", default=[])
    update.add_argument("--remove-label", action="append", default=[])
    update.add_argument("--milestone")
    update.add_argument("--assignee")
    update.add_argument("--review", help="open review reference; use 'none' to clear it")
    state = update.add_mutually_exclusive_group()
    state.add_argument("--close", action="store_true")
    state.add_argument("--reopen", action="store_true")
    update.add_argument("--apply", action="store_true")

    link = commands.add_parser("link")
    link.add_argument("iid", type=identifier)
    kind = link.add_mutually_exclusive_group(required=True)
    kind.add_argument("--blocked-by", type=identifier)
    kind.add_argument("--relates-to", type=identifier)
    link.add_argument("--apply", action="store_true")
    commands.add_parser("sync").add_argument("--apply", action="store_true")

    milestones = commands.add_parser("milestones")
    milestones.add_argument("--state", choices=(*MILESTONE_STATES, "all"), default="active")
    milestone_view = commands.add_parser("milestone-view")
    milestone_view.add_argument("milestone")
    milestone_view.add_argument("--raw", action="store_true")
    milestone_create = commands.add_parser("milestone-create")
    milestone_create.add_argument("title")
    milestone_create.add_argument("--description", default="")
    milestone_create.add_argument("--apply", action="store_true")
    milestone_update = commands.add_parser("milestone-update")
    milestone_update.add_argument("milestone")
    milestone_update.add_argument("--title")
    milestone_update.add_argument("--priority", choices=PRIORITY_TAGS)
    milestone_update.add_argument("--description-file", type=Path)
    state = milestone_update.add_mutually_exclusive_group()
    state.add_argument("--close", action="store_true")
    state.add_argument("--reopen", action="store_true")
    milestone_update.add_argument("--apply", action="store_true")
    return parser


def main(argv=None):
    args = argument_parser().parse_args(argv)
    try:
        with tracker_lock(args.directory, getattr(args, "apply", False)):
            run(args)
    except (Refusal, OSError, ValueError, KeyError) as error:
        print(f"REFUSE {args.cmd}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
