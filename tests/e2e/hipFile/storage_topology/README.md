# hipFile - Storage Topology and Filesystem

System-level suite for the Storage Topology and Filesystem feature of hipFile.

**Test name:** `tests/e2e/hipFile/storage_topology` (scenarios HF-STO-01 to HF-STO-13)

**Description**

1. The Storage Topology and Filesystem feature asks which block stacks and filesystems hipFile
   can use for the fastpath, and whether `ais-check` tells users the truth about them. Each
   scenario builds its stack on blank NVMe namespaces (ext4, XFS, raw block, LVM, MD RAID,
   dm-crypt, NVMe-oF) and mounts a filesystem on it.
2. On that volume the same test runs a user journey (a mixed-size dataset copied with `aiscp`)
   and a synthetic battery (strict, default and forced-POSIX I/O, verified on the GPU).
3. It compares the `ais-check` verdict, the data, the I/O path that was taken and the speed,
   and reports a regression, a finding, or a pass.

**Test type:** functional system test with negative checks (strict mode must fail on stacks
that `ais-check` reports not capable) and performance-regression checks (the fastpath must not
be at least 5x slower than the POSIX path). Destructive: it wipes the NVMe drives you list.

```mermaid
flowchart TD
    A["run.sh with --hf-allow-destructive and --hf-nvme-devices"] --> B{"Arguments, sudo and safety gate OK?"}
    B -- "no" --> X["Stop with an error and a non-zero exit code"]
    B -- "yes" --> C["Claim the blank NVMe drives"]
    C --> D{"Enough drives for this scenario?"}
    D -- "no" --> S["Skip this scenario, reported in summary.md"]
    D -- "yes" --> E["Build the stack: partition, LVM, MD, dm-crypt or NVMe-oF"]
    E --> F["Make and mount the filesystem"]
    F --> G["Journey: dataset, aiscp default and strict, hash, fsck, remount"]
    G --> H["Battery: ais-check, strict, default and POSIX I/O, I/O path counters, RAID scrub"]
    H --> I{"Regression found?"}
    I -- "yes" --> J["Test FAILS"]
    I -- "no" --> K["Test PASSES, findings are only reported"]
    J --> L["Tear down the stack in reverse order"]
    K --> L
    L --> M["At the end: wipe, discard and release the drives"]
    S --> N["Exit code 0 only if at least one test ran and none failed"]
    M --> N
```

Pass and fail criteria are in [Rules](#rules) below.

The journey is what a user does with such a volume, as the invoking (non-root) user:

- a dataset of mixed sizes is created on the volume: one large file (2304 MiB at
  `--hf-scale full`, more than the ~2 GiB chunk `aiscp` moves at a time), a file with an odd
  tail, a mid-size file, and files of 1 MiB - 1, 4095, 4096, 4097 and 100 bytes. At the default
  scale the large file is 64 MiB. Stacks on which the fastpath is known to be slow always use
  the default-scale sizes, and so does a volume without enough free space;
- every file is copied with `aiscp` in default mode and in strict mode, and the largest file is
  copied once more with hipFile forced onto the POSIX path. A fault shim counts the fastpath
  calls of each copy;
- each copy is hashed from disk after the page cache of the source and the copy is dropped;
- the volume is unmounted, checked with `e2fsck -fn` or `xfs_repair -n`, mounted again at the
  same path, and the default-mode copies are hashed again;
- `ais-check` is also run without root where the scenario asks for it, and the verdict is
  compared with the root one.

The battery then runs on the same volume as the independent cross-check:

- `ais-check -v` as root (and as the user where the scenario asks), plus the newer `ais-check`
  from the hipFile develop tree when it is available (`--hf-next-ais-check`);
- hipFile write + read in strict mode (`HIPFILE_ALLOW_COMPAT_MODE=false`), in default mode and
  forced onto the POSIX path (`HIPFILE_FORCE_COMPAT_MODE=true`), all verified on the GPU;
- the `roundtrip-verify` example in strict mode, and MD5 of the strict copy of the largest
  file through the POSIX path, so a fastpath that bypassed a layer would show up;
- the I/O path from three independent sources: hipFile's statistics (`n_nvfs_*` vs
  `n_posix_*`), an `LD_PRELOAD` shim counting `hipAmdFileRead`/`hipAmdFileWrite` calls, and
  the sector counters of every member device;
- on RAID stacks, a scrub (MD `check`, LVM `--syncaction check`) right after the array is
  created and again after the I/O.

## Rules

A test fails (regression) when:

- data is wrong, a default-mode transfer fails, or a RAID scrub finds more mismatched sectors
  after the I/O than right after creation;
- `ais-check` reports a volume capable but strict-mode I/O fails on it;
- hipFile runs strict-mode I/O on the fastpath on a volume that `ais-check` reports not
  capable, unless the newer `ais-check` agrees with the measurement (the rule changed upstream);
- the stack does not behave as the Storage Topology and Filesystem spec expects, unless the
  installed release documents a different rule (MD RAID and LVM parity RAID in older hipFile and
  ROCm releases);
- default mode sends reads or writes to a fastpath that is at least 5x slower than hipFile's
  own POSIX path on the same volume;
- a strict `aiscp` exits 0 with a copy that differs from the source, or an `aiscp` exits 0 but
  could not truncate the copy to the source size;
- a default-mode copy never called the fastpath on a volume that `ais-check` reports capable
  and on which strict I/O ran on the fastpath, or a forced-POSIX copy did;
- a member of a striped or mirrored stack was never written by the dataset copy;
- the filesystem check fails after the copies, or the copies differ after unmount and remount;
- default-mode `aiscp` of the large file takes at least 5x (and 2 s) longer on the fastpath
  than on the forced-POSIX path.

Gaps that the installed release documents, disagreements with the newer `ais-check` and
unexpected log messages are findings: reported in `summary.md`, not failing. So are a strict
copy of a file whose size is not a multiple of 4 KiB that fails while the block-aligned files
were copied on the fastpath, other `aiscp` output on a successful copy, an `ais-check` verdict
that differs between root and the invoking user, and a dataset reduced for lack of space.

## Scenarios

| ID | Scenario | How it runs here | Pass criteria |
| --- | --- | --- | --- |
| HF-STO-01 | ext4 `data=ordered` on local NVMe | Whole namespace | `nvme`, `yes`, FSTYPE `ext4 (ordered)`; strict I/O on the fastpath |
| HF-STO-02 | XFS on local NVMe | Whole namespace | `nvme`, `yes`; strict I/O on the fastpath |
| HF-STO-03 | ext4 `data=journal` / `data=writeback` | Whole namespace, mount option | `no`, FSTYPE names the mode; strict fails; default uses POSIX with no fastpath calls |
| HF-STO-04 | Raw NVMe block device | `hipFileWrite`/`Read` on `/dev/nvmeXn1` as root, at 0, 1 and 2 GiB | Strict and default I/O on the fastpath, data intact |
| HF-STO-05 | LVM linear / striped on NVMe | Linear LV spanning two PVs, plus raw strict I/O straddling the segment boundary; 2-way 64 KiB striped LV | `lvm`, `yes`; both PVs reached |
| HF-STO-06 | LVM raid1 / raid10 | 2 or 4 PVs; `ais-check` also run without root | `lvm`, `yes` as root; every leg written; scrub clean; non-root verdict compared with `unverified` |
| HF-STO-07 | LVM raid5 | 3 PVs | Storage Topology and Filesystem spec: not capable; older releases document it as capable (finding); scrub clean |
| HF-STO-08 | MD linear / RAID0 / RAID1 / RAID10 | 2, 3, 2, 4 partitions of `--hf-member-gib` GiB | `md`, capable (an older `ais-check` disagrees: finding); every member reached; scrub clean |
| HF-STO-09 | MD RAID5 / RAID6 | 3 and 4 partitions | `md`, not capable; strict fails; default falls back |
| HF-STO-12 | dm-crypt | Plain dm-crypt (aes-xts, throwaway key) on a partition | BACKING `crypt`; not capable; strict fails |
| HF-STO-13 | NVMe over Fabrics | In-kernel target (`nvmet`) exporting a partition over RDMA, or `nvme-loop` | `nvme`; capable over RDMA; strict copy MD5 matches |

Every scenario above except HF-STO-04 also runs the journey. `ais-check` is run without root as
well, and its verdict compared with the root one, in HF-STO-01, 02, 05 and 08 (HF-STO-06 has its
own non-root check). HF-STO-07, 09, 12 and 13 always use the default-scale dataset, because the
fastpath is slow or unavailable there. The journey checks that every member was written on
striped LVM, LVM raid1/raid10 and MD RAID0/1/10.

KPIs per stack: `<stack>_strict_read_gbps`, `<stack>_strict_write_gbps`,
`<stack>_default_read_gbps` and `<stack>_default_write_gbps`, plus
`<stack>_aiscp_default_gbps` and `<stack>_aiscp_posix_gbps` for the largest dataset file when
it is at least 512 MiB (`--hf-scale full`). `--hf-baseline` compares them.

### Data safety

The suite destroys the namespaces it is given, so it refuses any namespace that does not pass
the storage safety gate (`common/HARNESS.md`). A namespace is used only if:
- it is on the operator allow-list (`--hf-nvme-devices`, by serial number or kernel name);
- it is a whole NVMe namespace with no partitions, holders, mounts or swap, and does not back `/`;
- it has no on-disk signatures, reads zero at sampled offsets, and has utilisation (NUSE) under
  1 GiB, or under the value recorded right after this harness last wiped it;
- no other hftest session holds its lock.

Claims are keyed by controller serial, NSID and WWID, and are re-checked before release. Each
test discards its namespaces before building, so no earlier test's data is left under an
`--assume-clean` array. At the end, every claimed namespace is wiped and discarded.

### Emulation

- **HF-STO-13.** Without an active RDMA port the namespace is exported over `nvme-loop`, which
  has no PCIe device behind it; capability is then not expected.

### Scenarios not in this suite

HF-STO-10 (MD RAID1 with a SCSI member), HF-STO-11 (stacked LVM and MD), the multipath and loop
variants of HF-STO-12, HF-STO-14 (NFS over RDMA), HF-STO-15 (btrfs) and HF-STO-16 (tmpfs) are not
run by this suite. The Storage Topology and Filesystem spec still lists them.

## Bugs this suite currently reports

The reference run in `logs/reference-run.txt` was made on a P2PDMA host (Ubuntu 22.04 HWE
kernel 6.8, MI325X, Samsung PM9A3) with the latest ROCm and amdgpu driver builds available at the
time. The parity RAID, dm-crypt and NVMe-oF defects below reproduce on it. These product defects
make tests fail on purpose:

- **HF-STO-07, HF-STO-09.** On parity RAID (LVM raid5, MD RAID5 and RAID6), hipFile writes
  through the fastpath at 0.05 GB/s, 7 to 8x slower than its own POSIX path on the same
  volume (0.36 to 0.38 GB/s). Default mode picks the fastpath. `ais-check` and the docs say
  the volume is not capable, yet strict mode does not fail.
  The data and the parity are correct.
- **HF-STO-12 (crypt).** hipFile runs the fastpath on dm-crypt, which `ais-check` reports not
  capable. Reads run at 0.006 GB/s, about 300x slower than the POSIX path (about 2 GB/s), and
  default mode picks the fastpath. Copying a large file takes 11 s, against 0.3 s through the
  POSIX path. Writes run at 0.12 GB/s. The data is correct.
- **HF-STO-12 (multipath), no longer run.** hipFile ran strict-mode fastpath I/O on a
  dm-multipath map that `ais-check` reports not capable, on a host where `multipathd` made the
  map an emulation. The I/O was correct and ran at full speed.
- **HF-STO-13.** `ais-check` reports an NVMe-oF (`nvme-loop`)
  namespace as capable. Strict I/O fails with `ENODEV`, because the KFD finds no PCIe device
  behind it.

Findings (reported, not failing):

- MD RAID0, RAID1, RAID10 and the three stacked LVM/MD shapes run the fastpath with correct
  data and clean scrubs. Older `ais-check` releases report them not capable; the current one
  agrees with the measurement.
- Run without root, older `ais-check` releases report LVM raid1/raid10 LVs as `yes`. The
  current one reports `unverified`, as the Storage Topology and Filesystem spec expects.
- For LVM raid5, the current `ais-check` reports `no`, older releases `yes`.
- The KFD logs `amdgpu: Failed to write AIS file: -19` (and `read`) at error level for every
  expected fastpath rejection (loop, NVMe-oF, mixed members, btrfs).
- On stacks the KFD rejects (loop, NVMe-oF over `nvme-loop`, mixed-member RAID1), default mode
  tries the fastpath on every call and falls back after each rejection. Each call then logs
  one error line, and reads run 2.5-3x slower than forced POSIX on the same volume. If the
  kernel log goes to a slow console (for example a serial console), that is a likely part of
  that cost.
- `ais-check` reports BACKING `0:178` on btrfs: the anonymous device number, not the NVMe
  namespace.
- tmpfs accepts `O_DIRECT` on Linux 6.6 and later. The fastpath declines because of the
  filesystem, not for lack of `O_DIRECT`.

`summary.md` has the full list.

## Prerequisites

- A ROCm release that includes hipFile, and at least one AMD GPU on a P2PDMA kernel.
- Blank NVMe namespaces to destroy: at least 1, and 4 for RAID10 and RAID6. Single-namespace
  drives identified by serial number are the safest choice.
- Passwordless `sudo`, and `mdadm`, `lvm2`, `cryptsetup`, `gdisk`, `xfsprogs`, `btrfs-progs`,
  `wipefs`/`blkdiscard` (util-linux).
- The `nvmet` and `nvme-loop` modules (optional; HF-STO-13 skips without them).
- An active RDMA port (`--hf-nvmeof-traddr`) for real NVMe-oF over RDMA (optional).
- Python 3.10+ with `pytest` and `numpy`.

## How to run

### Mandatory arguments

The scenarios that build block stacks wipe NVMe drives, so they run only when both of these are
given. Without them the run stops before any test runs, prints what is missing and exits with
code 4; nothing is touched. (A run that skipped every scenario would exit 0 and look like a
pass, so the suite does not skip for these.)

| Argument | Environment equivalent | What it is for |
| --- | --- | --- |
| `--hf-allow-destructive` | `HFTEST_ALLOW_DESTRUCTIVE=1` | Confirms that the drives you list may be wiped: partitioned, formatted, discarded. |
| `--hf-nvme-devices <serial1>,<serial2>,...` | `HFTEST_NVME_DEVICES=<serial1>,<serial2>,...` | The allow-list: the only drives the suite may destroy. Controller serial numbers, or kernel names such as `nvme1n1`. |

The suite also needs passwordless `sudo` for the user that runs it (`sudo -n true` must succeed);
without it every scenario ends with an error.
Everything else has a default.

### Choosing the drives

1. List the NVMe namespaces and their serial numbers:

   ```bash
   lsblk -d -o NAME,SERIAL,MODEL,SIZE,MOUNTPOINTS
   ```

   Prefer the serial: it identifies the physical drive and stays the same across reboots, while a
   kernel name such as `nvme2n1` can change. The serial is a property of the controller. If a
   controller has more than one namespace, the suite refuses the serial and asks for the kernel
   name of the one to use.

2. Use only drives that hold nothing you need. `lsblk` does not show whether a drive is blank, so
   check each candidate (no output means no filesystem, RAID or partition-table signature):

   ```bash
   sudo wipefs --no-act /dev/<name>
   ```

   Never list the drive that holds `/`, or any drive with partitions, mounts, swap or data. The
   safety gate refuses them anyway (it also refuses a drive with 1 GiB or more allocated, or whose
   sampled blocks are not all zero), but the allow-list is the first line of defence.

3. List enough drives for what you want to run. A scenario that needs more drives than were
   cleared is skipped and says so (a documented, allowed skip). If every scenario of a run is
   skipped, the run exits non-zero.

   | Drives | Scenarios |
   | --- | --- |
   | 1 | ext4 (three modes), XFS, raw block device, dm-crypt, NVMe-oF (HF-STO-01..04, 12, 13) |
   | 2 | LVM linear and striped, LVM raid1, MD RAID1 and linear |
   | 3 | LVM raid5, MD RAID0 and RAID5 |
   | 4 | LVM raid10, MD RAID10 and RAID6 |

   For the whole suite list 4 drives.

4. A listed drive that is refused is left out, and the reason (partitions, signatures, mounted,
   allocated blocks, held by another session, not found) is recorded in
   `results/<timestamp>/logs/pool-claim-*.json`. If every listed drive is refused, each scenario
   ends with an error that shows the reasons, and the exit code is non-zero. A drive left over
   from a crashed session is refused until you clear it by hand.

### Commands

```bash
cd tests/e2e/hipFile/storage_topology
export ROCM_PATH=/opt/rocm            # if ROCm is installed elsewhere, point it there

# whole suite (about 10 minutes at the default scale)
./run.sh --hf-allow-destructive --hf-nvme-devices <serial1>,<serial2>,<serial3>,<serial4>

# the same with environment variables
export HFTEST_ALLOW_DESTRUCTIVE=1 HFTEST_NVME_DEVICES=<serial1>,<serial2>,<serial3>,<serial4>
./run.sh

# a subset, selected by test name with -k
./run.sh --hf-allow-destructive --hf-nvme-devices <serial1>,<serial2> -k "ext4 or xfs or lvm_on_nvme"
./run.sh --hf-allow-destructive --hf-nvme-devices <serial1> -k test_nvme_over_fabrics   # HF-STO-13 only

# larger transfers (1 GiB per transfer; the journey's large file is 2304 MiB)
./run.sh --hf-allow-destructive --hf-nvme-devices <serial1>,<serial2> --hf-scale full

# also refresh logs/reference-run.txt from this run
HF_EVIDENCE=1 ./run.sh --hf-allow-destructive --hf-nvme-devices <serial1>,<serial2>
```

A bare `./run.sh` is a safe way to see what is needed: it prints the missing-argument banner,
stops with exit code 4 and touches no drive. `./run.sh --collect-only` lists the scenarios.

Read the result in `results/<timestamp>/summary.md` (outcome per scenario, regressions and
findings). A `REGRESSION` line is a mismatch between hipFile and what the Storage Topology and
Filesystem spec expects. The exit code is non-zero when any test fails.

Other options: `--hf-member-gib N` (RAID member / LV size, default 16), `--hf-next-ais-check
PATH`, `--hf-nvmeof-traddr ADDR`, `--hf-baseline results.json`, `--hf-scratch DIR`
(default `/tmp/hftest-<user>`), `--hf-results DIR`.

### With the rocm-tests framework

From the repository root, in the rocm-tests virtual environment (the suite also needs `numpy`:
`pip install numpy`). Every test is marked `gpu_state.mutating`, so the framework skips it unless
`--gpu-state-mutations=allow` is given; that option cannot be combined with `-n`.

```bash
HFTEST_ALLOW_DESTRUCTIVE=1 HFTEST_NVME_DEVICES=<serial1>,<serial2>,<serial3>,<serial4> \
  pytest tests/e2e/hipFile/storage_topology --gpu-state-mutations=allow -v
```

- The `--hf-*` options above work on this command line when the suite directory is one of the
  paths, as here. When pytest is started on a wider path such as `tests/e2e/`, use the environment
  variables (`HFTEST_ALLOW_DESTRUCTIVE`, `HFTEST_NVME_DEVICES`, `HFTEST_SCRATCH`,
  `HFTEST_NEXT_AIS_CHECK`, `HFTEST_NVMEOF_TRADDR`).
- With `--gpu-state-mutations=allow` but without the drive arguments, every scenario ends with an
  error at setup that names what is missing; no drive is touched.
- The report is written to `output/hipfile/<timestamp>/` (`summary.md`, `results.json`, `logs/`).
- The run-level checks of `run.sh` (exit code 4 when an argument is missing, 5 when every test
  was skipped) apply to `run.sh` runs only, so a framework run of other areas is never stopped.

## Output

`results/<timestamp>/` is git-ignored. `logs/reference-run.txt` holds the summary and console output
of the reference run.

| File | Content |
| --- | --- |
| `summary.md`, `results.json` | Per-scenario outcome, verdicts, I/O summaries, regressions, findings, KPIs |
| `junit.xml`, `console.txt` | pytest output |
| `logs/` in `results/<timestamp>/` | Pool claim and release records, every block-stack command, worker and example logs |

## Known limitations

- MD linear skips on kernels without the md linear personality. Linux 6.8 removed it, and
  `CONFIG_MD_LINEAR` is not set on the reference host.
- HF-STO-13 uses `nvme-loop` on a host without an active RDMA port.
- On a P2PDMA host (Ubuntu 22.04 HWE kernel), strict `aiscp` fails for
  every file whose size is not a multiple of 4 KiB, with `Could not read from ... (-5030)
  (Internal GPU IO library error)`, and copies the block-aligned files on the fastpath. This
  matches the documented behaviour (the fastpath does not take unaligned requests; strict mode
  fails and default mode falls back), so the journey records it as a finding. Default-mode
  copies of the same files are identical.
- fio with a libhipfile engine is not installed. HF-STO-04 uses the `hfio` worker, which
  issues the same `O_DIRECT` `hipFileWrite`/`hipFileRead` calls.
- Stacks other than HF-STO-02 are tested with ext4 on top. At the default scale the large file
  and each battery transfer are 64 MiB; use `--hf-scale full` for 2304 MiB and 1 GiB.
