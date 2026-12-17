import errno
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from kbmod.reprojection import reproject_work_unit
from kbmod.work_unit import WorkUnit
from kbmod_cmdline import kbmod_repack_workunits as cli
from utils.utils_for_tests import get_absolute_data_path


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_legacy_shard(path):
    """Build the specific primary-SCI fixture even on Astropy with an empty primary."""
    with fits.open(path) as hdus:
        if hdus[0].header["NAXIS"] == 0:

            def header(hdu):
                # Older CompImageHDU can repeat EXTNAME when the name is assigned.
                hdr = hdu.header.copy()
                del hdr["EXTNAME"]
                hdr["EXTNAME"] = hdu.name
                return hdr

            science = fits.PrimaryHDU(hdus[1].data.astype("f4"), header=header(hdus[1]))
            var = fits.CompImageHDU(
                hdus[2].data.astype("f4"),
                header=header(hdus[2]),
                compression_type="RICE_1",
                quantize_level=-0.01,
            )
            compact = fits.HDUList([science, var, hdus[3].copy(), hdus[4].copy()])
        else:
            compact = None
    if compact is not None:
        compact.writeto(path, overwrite=True)
    with fits.open(path) as hdus:
        fits.append(path, hdus[0].data, header=hdus[0].header.copy())


class TestRepack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        original = WorkUnit.from_fits(
            get_absolute_data_path("shifted_wcs_diff_dimms_tiled.fits"), show_progress=False
        )
        wu = reproject_work_unit(original, original.get_wcs(0), parallelize=False, show_progress=False)
        wu.to_sharded_fits("head", str(cls.fixture))
        # Generate the historical layout even after the reprojection writer is fixed.
        for path in cls.fixture.glob("*_head"):
            write_legacy_shard(path)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.src = self.root / "source"
        shutil.copytree(self.fixture, self.src)
        self.head = self.src / "head"
        self.shard = self.src / "0_head"
        self.plan = self.root / "plan"
        self.journal = self.root / "log"
        self.out = self.root / "stage"

    def make(self, *args, ok=True, selection=None):
        code = cli.main(
            [
                "plan",
                "--plan-out",
                str(self.plan),
                *(selection or ["--head", str(self.head)]),
                *map(str, args),
            ]
        )
        self.assertEqual(code, 0 if ok else 1)
        return records(self.plan)

    def run_cli(self, *args, mode="apply", ok=True):
        code = cli.main(
            [
                mode,
                "--plan",
                str(self.plan),
                "--output-root",
                str(self.out),
                "--journal",
                str(self.journal),
                *args,
            ]
        )
        self.assertEqual(code, 0 if ok else 1)

    def test_complete_readers_and_restore(self):
        original = {p.name: p.read_bytes() for p in self.src.iterdir()}
        archive = self.root / "receipt"
        receipt = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in original.items())
        archive.write_text(receipt)
        rows = self.make("--receipts", archive)
        self.run_cli("--dry-run")
        self.assertFalse(self.out.exists() or self.journal.exists())
        self.run_cli()
        self.run_cli("--resume")
        self.run_cli(mode="verify")
        for row in rows[1:-1]:
            name = row["path"]
            self.assertEqual((self.out / name).read_bytes(), original[name][: row["after"]])
            self.assertEqual((self.src / name).read_bytes(), original[name])
        for lazy in (False, True):
            before, after = [
                WorkUnit.from_sharded_fits("head", str(d), lazy=lazy) for d in (self.src, self.out)
            ]
            if lazy:
                before.load_images()
                after.load_images()
            self.assertEqual(before._per_image_indices, after._per_image_indices)
            self.assertTrue(before.wcs.wcs.compare(after.wcs.wcs))
            a, b = before.im_stack, after.im_stack
            np.testing.assert_array_equal(a.times, b.times)
            for i in range(3):
                for x, y in [
                    (a.sci[i], b.sci[i]),
                    (a.var[i], b.var[i]),
                    (a.psfs[i], b.psfs[i]),
                    (a.get_mask(i), b.get_mask(i)),
                ]:
                    np.testing.assert_array_equal(x, y)
                self.assertEqual(np.nansum(a.sci[i] / a.var[i]), np.nansum(b.sci[i] / b.var[i]))
        # Restore by switching back to the preserved tree. Recheck original archive hashes.
        self.assertEqual(archive.read_text(), receipt)
        self.plan = self.root / "restore"
        self.make("--receipts", archive)
        self.plan = self.root / "compact"
        self.head = self.out / "head"
        compact = self.make()
        self.assertEqual(compact[-1]["uncertain_savings"], 0)

    def test_estimate_and_limits(self):
        self.assertFalse(self.make("--estimate")[-1]["applicable"])
        self.run_cli(ok=False)
        self.plan = self.root / "small"
        self.make("--max-shards", "1", ok=False)
        self.plan = self.root / "bytes"
        self.make("--max-read-gib", "0", ok=False)
        self.plan = self.root / "full"
        self.make()
        self.run_cli("--max-write-gib", "0", ok=False)
        self.assertFalse(self.out.exists())
        self.run_cli("--reserve-gib", "10000000", ok=False)
        self.assertFalse((self.out / "head").exists())

    def test_missing_and_invalid_layer(self):
        self.shard.rename(self.src / "3_head")
        self.make(ok=False)
        self.plan = self.root / "bad"
        self.make(selection=["--shard", str(self.src / "3_head")], ok=False)

    def test_shard_sample(self):
        self.shard.unlink()
        rows = self.make(selection=["--shard", str(self.src / "2_head")])
        self.assertTrue(rows[0]["sample"])
        self.run_cli()
        self.run_cli(mode="verify")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["2_head", "head"])

    def test_corrupt_or_unknown(self):
        raw = self.shard.read_bytes()
        with fits.open(self.shard) as hdus:
            start = hdus.fileinfo(4)["hdrLoc"]
        for i, data in enumerate(
            (raw[:-1], raw + b"junk", raw + raw[start:], raw[:-1] + bytes([raw[-1] ^ 1]))
        ):
            with self.subTest(i=i):
                self.plan = self.root / f"bad{i}"
                self.shard.write_bytes(data)
                self.make(ok=False)
                self.run_cli(ok=False)
        for key, value in [
            ("EXTVER", 2),
            ("EXTNAME", "SCI_1"),
            ("CRPIX1", 17),
            ("MJD", 2),
            ("IND_0", 3),
            ("BSCALE", 3),
            ("BLANK", 1),
            ("BZERO", 123),
            ("OTHER", "conflict"),
        ]:
            with self.subTest(key=key):
                self.plan = self.root / key
                self.shard.write_bytes(raw)
                with fits.open(self.shard, mode="update", disable_image_compression=True) as hdus:
                    hdus[4].header[key] = value
                self.make(ok=False)
        self.assertFalse(self.out.exists())

    def test_checksums(self):
        with fits.open(self.shard, disable_image_compression=True, mode="update") as hdus:
            for hdu in hdus:
                hdu.add_checksum()
            pos = hdus.fileinfo(3)["datLoc"]
        self.make()
        self.run_cli()
        self.run_cli(mode="verify")
        data = bytearray(self.shard.read_bytes())
        data[pos] ^= 1
        self.shard.write_bytes(data)
        self.plan = self.root / "corrupt"
        rows = self.make(ok=False)
        self.assertIn("DATASUM", rows[2]["reason"])

    def test_archive_conflict(self):
        receipt = self.root / "receipt"
        receipt.write_text("0" * 64 + "  head\n")
        self.make("--receipts", receipt, ok=False)
        self.run_cli(ok=False)
        self.assertFalse(self.out.exists())

    def test_aliases_and_inventory(self):
        protected = self.src / "protected"
        self.shard.rename(protected)
        original = protected.read_bytes()
        manifest = self.root / "heads"
        manifest.write_text("head\nother\n")
        shutil.copy(self.head, self.src / "other")
        (self.src / "0_other").symlink_to("protected")
        self.shard.symlink_to("protected")
        inventory = self.root / "inventory"
        inventory.write_text("protected\n")
        rows = self.make(
            "--source-root",
            self.src,
            "--max-workunits",
            "2",
            "--inventory",
            inventory,
            selection=["--manifest", str(manifest)],
            ok=False,
        )
        self.assertTrue(any(r.get("shared") and len(r.get("incoming", [])) == 2 for r in rows))
        for i, target in enumerate(["missing", "0_head", "../outside", "0_other"]):
            self.shard.unlink()
            self.shard.symlink_to(target)
            self.plan = self.root / f"links{i}"
            self.make(ok=False)
            self.assertEqual(os.readlink(self.shard), target)
        self.shard.unlink()
        os.link(protected, self.shard)
        self.plan = self.root / "hard"
        rows = self.make("--audit-links", ok=False)
        self.assertTrue(any(r.get("unseen_hard_links") == 1 for r in rows))
        self.assertEqual(protected.stat().st_nlink, 2)
        self.assertEqual(protected.read_bytes(), original)

    def test_symlinked_ancestors_and_destination(self):
        alias = self.root / "output"
        alias.symlink_to(self.src, target_is_directory=True)
        real = self.head
        self.head = alias / "head"
        self.make("--audit-links", ok=False)
        self.head = real
        self.plan = self.root / "valid"
        self.make()
        for self.out in (alias, alias / "child", self.src, self.src / "child"):
            self.run_cli(ok=False)
        self.assertTrue(alias.is_symlink())
        self.assertFalse((self.src / "child").exists())

    def test_changed_after_plan(self):
        self.make()
        self.shard.rename(self.src / "real")
        self.shard.symlink_to("real")
        self.run_cli(ok=False)
        self.assertTrue(self.shard.is_symlink())
        self.assertFalse((self.out / self.shard.name).exists())

    def test_plan_and_destination_tampering(self):
        self.make()
        self.run_cli()
        (self.out / "1_head").write_bytes(b"unrelated")
        self.run_cli("--resume", ok=False)
        self.run_cli(mode="verify", ok=False)
        self.assertEqual((self.out / "1_head").read_bytes(), b"unrelated")
        self.plan.write_bytes(self.plan.read_bytes().replace(b"verified", b"skipped"))
        self.run_cli("--resume", ok=False)

    def test_concurrent_edit(self):
        self.make()
        check = cli.check_source

        def change(file, path, row, head):
            path.touch()
            check(file, path, row, head)

        with patch.object(cli, "check_source", change):
            self.run_cli(ok=False)
        self.assertFalse((self.out / "head").exists())

    def test_io_failures(self):
        self.make()
        for i, err in enumerate((errno.ENOSPC, errno.EACCES)):
            with patch.object(cli, "publish", side_effect=OSError(err, os.strerror(err))):
                self.run_cli(*(["--resume"] if i else []), ok=False)
            self.assertEqual(records(self.journal)[-1]["state"], "failed")
            self.assertFalse((self.out / "head").exists())
        self.run_cli("--resume")
        self.run_cli(mode="verify")

    def test_publication_interruptions(self):
        self.make()
        publish = cli.publish
        for point in ("before", "both", "after"):
            self.journal = self.root / f"log-{point}"
            self.out = self.root / point

            def interrupt(fd, temp, name):
                if point == "both":
                    os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
                elif point == "after":
                    publish(fd, temp, name)
                raise KeyboardInterrupt()

            with patch.object(cli, "publish", interrupt), self.assertRaises(KeyboardInterrupt):
                self.run_cli()
            self.assertEqual(records(self.journal)[-1]["state"], "interrupted")
            self.run_cli("--resume")
            self.run_cli(mode="verify")
            self.assertEqual((self.out / "head").stat().st_nlink, 1)

    def test_collisions_and_torn_journal(self):
        self.make()
        self.journal.write_text("unrelated")
        self.run_cli(ok=False)
        self.assertEqual(self.journal.read_text(), "unrelated")
        self.assertFalse(self.out.exists())
        self.journal = self.root / "valid"
        self.run_cli()
        complete = self.journal.read_bytes()
        self.journal.write_bytes(complete + b'{"partial"')
        self.run_cli("--resume", ok=False)
        self.journal = self.root / "recovered"
        self.journal.write_bytes(complete)
        self.run_cli("--resume")
        self.run_cli(mode="verify")
        (self.out / "head").unlink()
        self.run_cli("--resume", ok=False)

    def test_destination_inserted_during_publication(self):
        self.make()
        publish = cli.publish

        def insert(fd, temp, name):
            (self.out / name).symlink_to(self.head)
            publish(fd, temp, name)

        saved = self.head.read_bytes()
        with patch.object(cli, "publish", insert):
            self.run_cli(ok=False)
        self.run_cli("--resume", ok=False)
        self.assertTrue((self.out / "head").is_symlink())
        self.assertEqual(self.head.read_bytes(), saved)

    def test_multi_head_relative_paths(self):
        for name in ["a", "b"]:
            shutil.copytree(self.fixture, self.src / name)
        manifest = self.root / "manifest"
        manifest.write_text("a/head\nb/head\n")
        rows = self.make(
            "--source-root",
            self.src,
            "--max-workunits",
            "2",
            "--audit-links",
            selection=["--manifest", str(manifest)],
        )
        self.assertEqual(rows[-1]["shards"], 6)
        self.run_cli()
        self.run_cli(mode="verify")
        a, b = [self.out / name / "1_head" for name in ("a", "b")]
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertFalse(a.samefile(b))

    def test_protected_control_paths_and_special_files(self):
        protected = self.root / "protected"
        protected.write_bytes(b"immutable")
        self.plan.symlink_to(protected)
        self.assertEqual(cli.main(["plan", "--head", str(self.head), "--plan-out", str(self.plan)]), 1)
        self.assertEqual(protected.read_bytes(), b"immutable")
        self.plan = self.root / "fifo"
        self.shard.unlink()
        os.mkfifo(self.shard)
        self.make(ok=False)
        self.assertTrue(self.shard.is_fifo())

    def test_link_created_after_plan(self):
        self.make()
        alias = self.root / "alias"
        os.link(self.shard, alias)
        self.run_cli(ok=False)
        self.assertTrue(alias.samefile(self.shard))
        self.assertEqual(alias.stat().st_nlink, 2)

    def test_protect_new_output_hard_link(self):
        self.make()
        self.run_cli()
        ready = next(r for r in records(self.journal) if r["state"] == "ready")
        alias = self.out / ready["temp"]
        dest = self.out / ready["path"]
        os.link(dest, alias)
        self.run_cli("--resume", ok=False)
        self.assertTrue(alias.samefile(dest))

    def test_journal_conflict(self):
        self.make()
        self.run_cli()
        self.journal.write_bytes(self.journal.read_bytes().replace(b'"after": ', b'"after": 1', 1))
        self.run_cli(mode="verify", ok=False)
        self.run_cli("--resume", ok=False)
