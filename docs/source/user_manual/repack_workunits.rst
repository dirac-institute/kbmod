Staging smaller reprojected WorkUnits
=====================================

Use ``kbmod-repack-workunits`` to make a **private copy** of an explicitly
selected, quiescent dataset. It has no replacement, deletion, discovery or
scheduler mode. Keep the original tree and its receipts. A staged copy
consumes extra space and does not reclaim any source blocks.

Supported files
---------------

A supported head has NUMIMG, NCON, REPRJCTD, global WCS, KBMOD_CONFIG
and IMG_META. Layer *i* is the sibling named ``i_<head>``. The legacy
layout has a float32 SCI primary, a Rice-compressed VAR binary table,
an 8-bit mask, a PSF and a final SCI image extension. KBMOD looks up
SCI by name, which must select the primary. The tool checks the physical
layout, logical reader selection, dimensions, MJD, WCS, constituent
indices, FITS checksums when present and raw science bytes. It decodes
VAR in strips. Both science headers must agree except for the different
primary and extension structural cards and their own checksum cards.

Staging streams the exact FITS prefix ending after the padded PSF.
A four-HDU shard or head is copied unchanged so a complete selection
remains readable. Equal pixels in different layers never cause either
file to be dropped. Unknown dialects, extra HDUs, inconsistent cards,
truncation, conflicting hashes and missing layers stop the batch.
Without trusted original checksums, matching duplicates cannot establish
the integrity of unrelated data or detect identical pre-existing corruption.

Pilot
-----

Use a trusted POSIX host with directory-relative operations, hard links,
directory fsync and advisory locks. Obtain site coordination and exclude
writers. Use a private, real scratch directory outside the source tree.
All path components must be free of symlinks. Use paths without ``..``.
Do not pass untrusted plans or journals. The plan digest detects changes
and is not a signature.

In this example, the working directory contains an isolated ``input``
tree and a private ``review`` directory. The head is ``input/patch/head``.
Create a manifest with one head per line relative to the source root.
Explicit ``--head`` and repeatable ``--shard`` paths are relative to the
working directory. The latter also inspects the corresponding head and
makes a **sample only**. Never publish a sample as a complete WorkUnit.

.. code-block:: bash

   set -eu
   umask 077
   mkdir review
   printf '%s\n' patch/head > review/heads.txt
   kbmod-repack-workunits plan --source-root input --manifest review/heads.txt \
     --estimate --audit-links --plan-out review/estimate.jsonl
   kbmod-repack-workunits plan --source-root input --manifest review/heads.txt \
     --max-workunits 1 --max-shards 4 --max-read-gib 4 --audit-links \
     --plan-out review/pilot.jsonl

Estimates read headers only and cannot be applied. Full verification
is the default for plan. If the archive has checksums, export the
selected entries to a separate file and add ``--receipts review/old.sha256``
to the full plan. Each line contains a SHA-256 hex digest, two spaces
and a source-root-relative filename. Include the head and every selected
layer exactly once. Keep the original archive records intact.

Review the JSON lines, including all skipped paths and link reports,
and record the final plan digest. A missing footer, nonzero exit,
``applicable: false`` or any unexplained discrepancy means **stop**.
Obtain approval for that specific plan before staging.

.. code-block:: bash

   set -eu
   set -- --plan review/pilot.jsonl --output-root review/copy --journal review/pilot.journal.jsonl
   kbmod-repack-workunits apply "$@" --dry-run --max-write-gib 4
   kbmod-repack-workunits apply "$@" --max-write-gib 4 --reserve-gib 1
   kbmod-repack-workunits verify "$@"

The output root and journal must be new and separate, with existing
parents. Verification is read-only. For a complete pilot, also compare
eager and materialized lazy readers using the KBMOD version that will
consume the product.

.. code-block:: python

   from kbmod.work_unit import WorkUnit
   import numpy as np

   for lazy in (False, True):
       a, b = [WorkUnit.from_sharded_fits("head", p, lazy=lazy)
               for p in ("input/patch", "review/copy/patch")]
       if lazy:
           a.load_images()
           b.load_images()
       np.testing.assert_array_equal(a.im_stack.times, b.im_stack.times)
       for i in range(len(a.im_stack)):
           np.testing.assert_array_equal(a.im_stack.sci[i], b.im_stack.sci[i])
           np.testing.assert_array_equal(a.im_stack.var[i], b.im_stack.var[i])
           np.testing.assert_array_equal(a.im_stack.get_mask(i), b.im_stack.get_mask(i))
           np.testing.assert_array_equal(a.im_stack.psfs[i], b.im_stack.psfs[i])

Links and space
---------------

Every run checks ancestors, rejects links and special inputs and refuses
multiply linked files. ``--audit-links`` adds a reverse map for the named
paths, including expected siblings. Supply ``--inventory review/paths.txt``
to include other explicit paths for reporting only (default limit 10,000).
Relative link targets are reported lexically from their parent. No link
is traversed. An unlisted target might exist or be dangling. Even a link
count of one cannot rule out incoming symlinks. Reconcile cross-WorkUnit
references, unknown aliases and unseen hard links with the archive owner.

Allocated bytes count each observed device and inode once, including
inventory entries. Logical savings are the omitted trailing bytes.
Treat all potential physical savings as uncertain. Shared blocks, snapshots,
other names and allocation units can affect physical space.

The tool uses one worker, 1 MiB copy chunks and one new temporary inode
at a time. Allow the full staged size plus control files, allocation
rounding, any interrupted partials and a reserve. The byte limits bound
selected file sizes, not total I/O. Validation reads data multiple times.
For large campaigns, deduplicate and review the head manifest, resolve
shared dependencies across batches, then partition by whole heads. For
example, use ``split -l 10 review/heads.txt review/batch-`` and set explicit
WorkUnit, shard and byte limits for each batch. Use distinct plans,
receipt subsets, output roots and journals. Run serially under site
limits. Memory for indices scales with entries in one batch.

Interruptions and recovery
--------------------------

The journal binds each path, old and new SHA-256, byte counts, tool
source digest, plan digest, output root and publication inode. The
writer flushes and verifies a unique sibling temporary file, rechecks
the source, then publishes via a no-overwrite hard link and removes
the temporary name. The journal records readiness before publication.
A crash can leave both names on that one new inode. Resume checks the
journal, inode and content before completing the operation.

After resolving a transient error, use the same plan, journal, version
and paths. Keep the output private until all checks succeed.

.. code-block:: bash

   set -eu
   set -- --plan review/pilot.jsonl --output-root review/copy --journal review/pilot.journal.jsonl
   kbmod-repack-workunits apply "$@" --resume --max-write-gib 4 --reserve-gib 1
   kbmod-repack-workunits verify "$@"

An unpublished partial may remain under its random name. Preserve it
for inspection. A restart creates a fresh temporary file. If the final
journal line tore, keep the damaged log, copy only complete newline-
terminated records to a new private journal and retry with that path.
If there is no intact opening record, a missing completed output, a
changed source or any hash conflict, stop and investigate. Use a new
reviewed plan and fresh root for a clean restart. Never edit a receipt
to force acceptance.

To roll back, point readers back to the untouched source and verify its
original receipt with a new full plan. Preserve the old and staged
receipts separately. The plan and journal map each old digest to its
new digest. Recompute archive checksums independently and repeat reader
validation before considering a separate authorization for cleanup.
Staged files are private new files. Site ownership, ACLs and extended
attributes are not migrated. This tool cannot authorize cutover or
in-place replacement.
