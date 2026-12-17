"""Plan, stage and verify reprojected WorkUnits. There is no source mutation mode."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import secrets
import sys
from contextlib import nullcontext
from pathlib import Path

from . import _shard_fits, _shard_paths
from ._shard_fits import chunks, inspect_fits, require
from ._shard_paths import Inventory, absolute, directory, identity, lstat, regular, snapshot, sync, unchanged


def revision():
    digest = hashlib.sha256()
    for module in (__file__, _shard_fits.__file__, _shard_paths.__file__):
        digest.update(Path(module).read_bytes())
    return digest.hexdigest()


def encode(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()


def paths(manifest, root, limit):
    with regular(absolute(manifest)) as file:
        for i, line in enumerate(file):
            require(i < limit, "manifest limit exceeded")
            name = line.decode().strip()
            require(name, "blank manifest entry")
            yield absolute(root / name)


def groups(args, root):
    if args.shard:
        require(len(args.shard) <= args.max_shards, "shard limit exceeded")
        selected = {}
        for name in args.shard:
            path = absolute(name)
            number, sep, base = path.name.partition("_")
            require(sep and base and str(int(number)) == number and int(number) >= 0, "invalid shard name")
            selected.setdefault(path.with_name(base), []).append(int(number))
        yield from selected.items()
    elif args.head:
        yield absolute(args.head), None
    else:
        for path in paths(args.manifest, root, args.max_workunits):
            yield path, None


def receipts(args):
    """Optional sha256sum text exported from an immutable archive receipt."""
    expected = {}
    if args.receipts:
        require(not args.estimate, "archive comparisons require full verification")
        with regular(absolute(args.receipts)) as file:
            for line in file:
                digest, name = line.decode().rstrip("\n").split("  ", 1)
                require(len(digest) == 64 and len(bytes.fromhex(digest)) == 32, "invalid archive hash")
                require(
                    name not in expected and len(expected) < args.max_workunits + args.max_shards,
                    "duplicate or excess receipt",
                )
                expected[name] = digest.lower()
    return expected


def plan(args):
    first = args.head or (args.shard or [args.manifest])[0]
    root = absolute(args.source_root or absolute(first).parent)
    audit = Inventory() if args.audit_links or args.inventory else None
    totals = dict(workunits=0, shards=0, before=0, after=0, skipped=0)
    expected = receipts(args)
    seen = set()
    digest = hashlib.sha256()
    with regular(absolute(args.plan_out), "xb") as out:

        def write(record):
            line = encode(record)
            digest.update(line)
            out.write(line)

        write(
            dict(
                source=str(root),
                revision=revision(),
                nonce=secrets.token_hex(16),
                estimate=args.estimate,
                sample=bool(args.shard),
                audit="listed paths only, incoming links outside inventory unknown" if audit else None,
                receipts=bool(args.receipts),
            )
        )
        if args.inventory:
            for path in paths(args.inventory, root, args.max_inventory):
                audit.add(path)

        def inspect(path, owner, index=None, head=None):
            rel = str(path.relative_to(root))
            require(rel not in seen, "duplicate input")
            seen.add(rel)
            if audit:
                audit.add(path, owner)
            try:
                with regular(path) as file:
                    st = os.fstat(file.fileno())
                    totals["before"] += st.st_size
                    require(totals["before"] <= args.max_read_gib, "source byte limit exceeded")
                    info = inspect_fits(file, index, head, args.estimate)
                    unchanged(path, file, snapshot(st))
                    if args.receipts:
                        require(
                            expected.pop(rel, None) == info["sha256"],
                            "missing or conflicting archive SHA-256",
                        )
                totals["after"] += info["after"]
                write(
                    dict(
                        path=rel,
                        source_stat=snapshot(st),
                        state="estimate" if args.estimate else "verified",
                        **info,
                    )
                )
                return info
            except Exception as exc:
                totals["skipped"] += 1
                write(dict(path=rel, state="skipped", reason=str(exc)))
                return None

        for path, selected in groups(args, root):
            totals["workunits"] += 1
            require(totals["workunits"] <= args.max_workunits, "WorkUnit limit exceeded")
            head = inspect(path, path)
            if not head:
                continue
            layers = range(head["layers"]) if selected is None else sorted(selected)
            totals["shards"] += len(layers)
            require(totals["shards"] <= args.max_shards, "shard limit exceeded, partition by head")
            indices = set()
            for i in layers:
                shard = inspect(path.with_name(f"{i}_{path.name}"), path, i, head)
                if shard:
                    require(indices.isdisjoint(shard["indices"]), "repeated constituent across layers")
                    indices.update(shard["indices"])
            if selected is None and not totals["skipped"]:
                require(len(indices) == head["constituents"], "missing constituent")
        require(totals["workunits"], "empty selection")
        if not totals["skipped"]:
            require(not expected, "unselected archive receipt entries")
        if audit:
            for record in audit.report():
                write(record)
            totals["allocated_once"] = sum(g["allocated"] for g in audit.groups.values())
        totals.update(
            applicable=not args.estimate and not totals["skipped"],
            reclaimable=0,
            logical_savings=totals["before"] - totals["after"] if not totals["skipped"] else None,
            uncertain_savings=totals["before"] - totals["after"] if not totals["skipped"] else None,
        )
        digest.update(encode(totals))
        totals["plan"] = digest.hexdigest()
        out.write(encode(totals))
        out.flush()
        sync(out.fileno())
        print(json.dumps(totals))
        return int(bool(totals["skipped"]))


def read_plan(file):
    """Check the entire seal before any writes. Keep only line digests for the second pass."""
    digest = hashlib.sha256()
    checks = []
    for line in file:
        record = json.loads(line)
        if "plan" in record:
            digest.update(encode({k: v for k, v in record.items() if k != "plan"}))
            require(line.endswith(b"\n"), "torn plan")
            require(not file.read(1) and record["plan"] == digest.hexdigest(), "plan changed")
            require(record["applicable"] and not header["estimate"], "skipped or unverified plan")
            return header, record, checks
        if not checks:
            header = record
            require(header["revision"] == revision(), "different tool revision")
        digest.update(line)
        checks.append(hashlib.sha256(line).digest())
    raise ValueError("incomplete plan")


def entries(file, checks):
    file.seek(0)
    for check in checks:
        line = file.readline()
        require(hashlib.sha256(line).digest() == check, "plan changed during run")
        row = json.loads(line)
        if "state" in row:
            require(row["state"] == "verified", "not verified")
            yield row


def check_copy(file, row, head):
    result = inspect_fits(file, row["index"], head)
    require(
        result["before"] == result["after"] == row["after"] and result["sha256"] == row["staged_sha256"],
        "staged content mismatch",
    )


def check_source(file, path, row, head):
    info = inspect_fits(file, row["index"], head)
    require(all(row[k] == v for k, v in info.items()), "stale source hash or layout")
    unchanged(path, file, row["source_stat"])


class Journal:
    def __init__(self, file, context, writing):
        self.file = file
        self.context = context
        self.writing = writing
        self.ready = {}
        self.completed = set()
        self.stat = identity(os.fstat(file.fileno()))
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file.seek(0)
        require(file.readline() == encode(dict(**context, state="opened")), "unknown journal or output root")
        self.previous = hashlib.sha256(encode(context)).hexdigest()
        for line in file:
            require(line.endswith(b"\n"), "torn journal, restore last complete records in a new journal")
            event = json.loads(line)
            recorded = event.pop("chain")
            require(self.chain(event) == recorded, "journal checksum mismatch")
            require(all(event[k] == v for k, v in context.items()), "unrelated journal")
            if event["state"] in ("unchanged", "verified", "staged"):
                self.completed.add(event["path"])
            if event["state"] == "ready":
                self.ready[event["path"]] = (event["inode"], event["temp"])

    def chain(self, event):
        self.previous = hashlib.sha256(self.previous.encode() + encode(event)).hexdigest()
        return self.previous

    def log(self, row, state, reason="", **extra):
        if self.writing:
            st = os.fstat(self.file.fileno())
            require(st.st_nlink == 1 and identity(st) == self.stat, "journal changed")
            fields = {k: row[k] for k in ("path", "before", "after", "sha256", "staged_sha256")}
            event = dict(**self.context, **fields, state=state, reason=reason, **extra)
            event["chain"] = self.chain(event)
            self.file.write(encode(event))
            self.file.flush()
            sync(self.file.fileno())


def publish(fd, temp, name):
    """Atomic no-clobber publication. Both names can exist after a crash."""
    os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    os.unlink(temp, dir_fd=fd)
    sync(fd)


def verify_existing(dest, row, head, log, repair=False):
    st = lstat(dest)
    receipt = log.ready.get(row["path"])
    require(receipt and receipt[0] == identity(st), "unrelated destination")
    temp = dest.with_name(receipt[1])
    require(temp.parent == dest.parent and temp.name.startswith(".repack-"), "unsafe journal")
    pair = st.st_nlink == 2 and row["path"] not in log.completed and os.path.samestat(st, lstat(temp))
    with regular(dest, links=2 if pair else 1) as file:
        check_copy(file, row, head)
        unchanged(dest, file, snapshot(st))
        if pair:
            require(repair, "publication interrupted, resume apply")
            with directory(dest.parent) as fd:
                require(
                    os.path.samestat(st, os.stat(temp.name, dir_fd=fd, follow_symlinks=False)), "temp changed"
                )
                os.unlink(temp.name, dir_fd=fd)
                sync(fd)
    require(lstat(dest).st_nlink == 1, "unexpected links")


def stage(source, dest, row, head, log, args):
    with regular(source) as file:
        unchanged(source, file, row["source_stat"])
        try:
            lstat(dest)
        except FileNotFoundError:
            require(
                args.command == "apply" and (not log or row["path"] not in log.completed), "missing output"
            )
        else:
            check_source(file, source, row, head)
            verify_existing(dest, row, head, log, log.writing)
            return "verified"
        if args.dry_run:
            check_source(file, source, row, head)
            return "dry-run"

        with directory(dest.parent, create=True) as fd:
            st = os.fstat(fd)
            require(st.st_uid == os.geteuid() and not st.st_mode & 0o077, "need private output directory")
            space = os.fstatvfs(fd)
            require(
                space.f_bavail * space.f_frsize >= args.reserve_gib + row["after"], "insufficient free space"
            )
            temp = ".repack-" + secrets.token_hex(16)
            log.log(row, "started", temp=temp)
            raw = os.open(temp, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
            with os.fdopen(raw, "w+b") as out:
                for data in chunks(file, row["after"]):
                    out.write(data)
                out.flush()
                sync(raw)
                before = snapshot(os.fstat(raw))
                check_copy(out, row, head)
                log.log(row, "ready", temp=temp, inode=before[:2])
                check_source(file, source, row, head)
                if row["index"] is not None:
                    require(
                        snapshot(lstat(source.with_name(Path(head["path"]).name))) == head["source_stat"],
                        "head changed",
                    )
                require(os.path.samestat(st, lstat(dest.parent)), "destination parent changed")
                unchanged(dest.with_name(temp), out, before)
                require(before[-1] == 1, "temporary link count")
                publish(fd, temp, dest.name)
                published = lstat(dest)
                require(identity(published) == before[:2] and published.st_nlink == 1, "publication changed")
        return "unchanged" if row["before"] == row["after"] else "staged"


def run(args):
    root = absolute(args.output_root)
    journal = absolute(args.journal)
    fresh = args.command == "apply" and not args.resume
    with regular(absolute(args.plan)) as file:
        header, summary, checks = read_plan(file)
        source = absolute(header["source"])
        require(not source.is_relative_to(root) and not root.is_relative_to(source), "overlapping trees")
        require(
            not journal.is_relative_to(root) and not journal.is_relative_to(source), "journal in data tree"
        )
        if args.command == "apply":
            require(summary["after"] <= args.max_write_gib, "write limit exceeded")
        if fresh:
            try:
                lstat(journal)
            except FileNotFoundError:
                pass
            else:
                raise ValueError("journal exists, use --resume for a matching run")
            with directory(root.parent) as fd:
                if args.dry_run:
                    try:
                        lstat(root)
                    except FileNotFoundError:
                        pass
                    else:
                        raise ValueError("output exists")
                else:
                    os.mkdir(root.name, 0o700, dir_fd=fd)
                    sync(fd)

        context = None
        if not (fresh and args.dry_run):
            with directory(root) as fd:
                st = os.fstat(fd)
                require(st.st_uid == os.geteuid() and not st.st_mode & 0o077, "need private output root")
                context = dict(
                    plan=summary["plan"], revision=header["revision"], output=str(root), root=identity(st)
                )

            if fresh:
                with regular(journal, "xb") as new:
                    new.write(encode(dict(**context, state="opened")))
                    new.flush()
                    sync(new.fileno())
        writing = args.command == "apply" and not args.dry_run
        with (
            nullcontext() if fresh and args.dry_run else regular(journal, "a+b" if writing else "rb")
        ) as events:
            log = Journal(events, context, writing) if events else None
            head = None
            counts = {}
            for row in entries(file, checks):
                rel = Path(row["path"])
                require(not rel.is_absolute() and ".." not in rel.parts, "path escape")
                if row["index"] is None:
                    head = row
                    parent = rel
                else:
                    require(rel == parent.with_name(f'{row["index"]}_{parent.name}'), "wrong shard path")
                if context:
                    require(identity(lstat(root)) == context["root"], "output root changed")
                    require(identity(lstat(journal)) == log.stat, "journal moved")
                try:
                    state = stage(source / rel, root / rel, row, head, log, args)
                    if log:
                        log.log(row, state)
                    counts[state] = counts.get(state, 0) + 1
                except BaseException as exc:
                    if log:
                        log.log(
                            row, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", str(exc)
                        )
                    raise
            print(json.dumps(dict(plan=summary["plan"], counts=counts, sample=header["sample"])))
    return 0


def gib(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected nonnegative finite GiB")
    return int(value * 2**30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan", help="inspect explicit inputs without modifying them")
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--head")
    inputs.add_argument("--manifest", help="one WorkUnit head per line")
    inputs.add_argument("--shard", action="append", help="explicit shard sample, repeatable")
    p.add_argument("--source-root", help="base for relative paths, defaults to input parent")
    p.add_argument("--estimate", action="store_true", help="headers only, cannot apply")
    p.add_argument("--receipts", help="sha256sum text for all selected inputs relative to source root")
    p.add_argument("--audit-links", action="store_true")
    p.add_argument("--inventory", help="additional paths for link reporting only")
    p.add_argument("--max-inventory", type=int, default=10000)
    p.add_argument("--max-workunits", type=int, default=1)
    p.add_argument("--max-shards", type=int, default=1000)
    p.add_argument("--max-read-gib", type=gib, default="4")
    p.add_argument("--plan-out", required=True)
    for name in ["apply", "verify"]:
        p = commands.add_parser(name)
        p.add_argument("--plan", required=True)
        p.add_argument("--output-root", required=True)
        p.add_argument("--journal", required=True)
        if name == "apply":
            p.add_argument("--max-write-gib", type=gib, default="4")
            p.add_argument("--reserve-gib", type=gib, default="1")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        return plan(args) if args.command == "plan" else run(args)
    except Exception as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
