"""POSIX path operations for private, quiescent staging directories."""

import os
import stat
from contextlib import contextmanager
from pathlib import Path

from ._shard_fits import require


def absolute(path):
    path = Path(path)
    require(".." not in path.parts and path.anchor != "//", "unsafe path")
    return path.absolute()


def identity(st):
    return [st.st_dev, st.st_ino]


def snapshot(st):
    return identity(st) + [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_nlink]


def sync(fd):
    os.fsync(fd)


@contextmanager
def directory(path, create=False):
    """Pin each ancestor before using it. Never follow a link, including during mkdir."""
    path = absolute(path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            try:
                st = os.stat(part, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(part, 0o700, dir_fd=fd)
                sync(fd)
                st = os.stat(part, dir_fd=fd, follow_symlinks=False)
            require(stat.S_ISDIR(st.st_mode), f"unsafe directory component {part}")
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            require(os.path.samestat(st, os.fstat(fd)), "directory changed")
        yield fd
    finally:
        os.close(fd)


def lstat(path):
    with directory(path.parent) as fd:
        return os.stat(path.name, dir_fd=fd, follow_symlinks=False)


def check_regular(st, links=1):
    require(stat.S_ISREG(st.st_mode), "symlink or special file")
    require(st.st_nlink == links, "hard-linked file")


@contextmanager
def regular(path, mode="rb", links=1):
    """Open existing inputs read-only or exclusively create new files. Only journals append."""
    with directory(path.parent) as fd:
        if mode == "xb":
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        else:
            before = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
            check_regular(before, links)
            flags = os.O_RDWR | os.O_APPEND if mode == "a+b" else os.O_RDONLY
        raw = os.open(path.name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=fd)
        with os.fdopen(raw, mode) as file:
            current = os.fstat(raw)
            check_regular(current, links)
            if mode == "xb":
                sync(fd)
            else:
                require(snapshot(current) == snapshot(before), "file changed during open")
            yield file


def unchanged(path, file, expected):
    require(snapshot(os.fstat(file.fileno())) == expected == snapshot(lstat(path)), f"stale input {path}")


class Inventory:
    """Reverse edges for explicitly named paths only. No walk or symlink traversal."""

    def __init__(self):
        self.paths = {}
        self.groups = {}
        self.edges = {}

    def add(self, path, owner=None):
        name = str(path)
        item = self.paths.setdefault(name, dict(path=name, owners=[]))
        if owner is not None and str(owner) not in item["owners"]:
            item["owners"].append(str(owner))
        try:
            parent = Path("/")
            for part in path.parts[1:]:
                with directory(parent) as fd:
                    st = os.stat(part, dir_fd=fd, follow_symlinks=False)
                    if stat.S_ISLNK(st.st_mode):
                        target = os.readlink(part, dir_fd=fd)
                        link = parent / part
                        dest = os.path.normpath(parent / target / path.relative_to(link))
                        item.update(link=str(link), target=target, lexical_target=dest, ancestor=link != path)
                        self.edges.setdefault(dest, set()).add(name)
                        return
                parent /= part
            if stat.S_ISREG(st.st_mode):
                key = tuple(identity(st))
                group = self.groups.setdefault(
                    key, dict(paths=set(), links=st.st_nlink, allocated=st.st_blocks * 512)
                )
                group["paths"].add(name)
            else:
                item["error"] = "special file or directory"
        except OSError as exc:
            item["error"] = str(exc)

    def report(self):
        for name, item in self.paths.items():
            incoming = sorted(self.edges.get(name, ()))
            owners = set(item["owners"])
            for alias in incoming:
                owners.update(self.paths[alias]["owners"])
            yield dict(
                audit=item,
                incoming=incoming,
                shared=len(owners) > 1,
                outside_inventory="link" in item and item["lexical_target"] not in self.paths,
            )
        for key, group in self.groups.items():
            names = sorted(group["paths"])
            yield dict(
                inode=key,
                paths=names,
                unseen_hard_links=max(0, group["links"] - len(names)),
                allocated=group["allocated"],
                shared=len({o for n in names for o in self.paths[n]["owners"]}) > 1,
            )
