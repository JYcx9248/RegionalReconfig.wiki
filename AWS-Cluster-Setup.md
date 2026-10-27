# Running rtier on an AWS testbed

This page takes a cluster of AWS instances from a fresh clone of the repository to finished
experiment runs. The data is prepared beforehand on the lab server: the index, the ground truth,
the partitions and the warmup snapshots of the initial nodes. Here it is copied over, and the
experiments run with `scripts/run_cluster.py`. Section 6 is a short check to run first: on CPU
instances, it shows that a snapshot made on the lab server is reused on AWS.

The examples use Wikipedia (`/netsys/chenxu/...`), the user `ubuntu`, and private addresses
10.0.1.11 to 10.0.1.18 for the node hosts.

## How the pieces fit

- **The control machine** (one): builds the code, runs `run_cluster.py`, the controller and the
  load generator. It keeps the index files the nodes need, and the results.
- **The node hosts** (one per data node, e.g. 8 for a 4 → 8 scale-out): each runs one data node
  (`rtier_node`) and its agent. They need no clone and no build: at the start of every run,
  `run_cluster.py` copies the binaries, `config.yaml` and the index files to them over SSH.
- **The paths are the lab server's, on every machine.** Stage records and warmup snapshots name
  files by absolute path (`/netsys/chenxu/...` for Wikipedia, `/data-ssd/chenxu/...` for Amazon),
  so each machine mounts its data disk at those paths. The binaries land on every host at the
  control machine's repository path.
- **The warmup snapshot** of an initial node holds that node's raw vectors, made on the lab
  server. The node's host keeps it under the same `SnapshotDir`. A run restores it there and starts
  the node on it, so no host needs the index's page file.

## 1. Launch the instances

- **Region:** `us-east-2`, the account's region. Use one availability zone that offers the
  instance type, and a cluster placement group in it for bandwidth. You can do this in the
  console, or with the AWS CLI:
  ```sh
  aws ec2 describe-instance-type-offerings --region us-east-2 --location-type availability-zone \
      --filters Name=instance-type,Values=g6.4xlarge --query 'InstanceTypeOfferings[].Location' --output text
  aws ec2 create-placement-group --region us-east-2 --group-name rtier --strategy cluster
  ```
- **Instance type: g6.4xlarge for every machine, the control machine included.** That is 16
  vCPUs, 64 GiB, one L4 GPU and a 600 GB NVMe instance store. The engine is built on the control
  machine for that machine's CPU (`-march=native`) and GPU (CUDA architecture). `run_cluster.py`
  refuses hosts that the build cannot run on, so one instance type makes the default build fit
  every machine.
- **vCPU quota:** "Running On-Demand G and VT instances" (L-DB2E81BA) must cover 16 vCPUs per
  machine: 144 for 8 hosts and the control machine.
- **AMI:** the same on every machine: "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu
  24.04)", which has the NVIDIA driver and the CUDA toolkit. Only the two binaries are copied to
  the hosts, so the libraries they link (OpenMP, liburing, the CUDA runtime) must already be there.
- **Storage:**
  - a root EBS volume of 100 GB (gp3) for the repository, the build, the logs and the results;
  - the instance store for the data. It is erased when an instance stops or terminates (a reboot
    keeps it), so keep anything you will need again in S3 (section 5).
- **Security group:**
  - inbound SSH (22) from your address and from the lab server's public address
    (`curl -s https://checkip.amazonaws.com` on the lab server shows it);
  - all traffic from the security group itself. The controller listens on 7100 and 7101; the
    data nodes, the agents and the transfers use ephemeral ports.
- **S3 (optional):** to keep data across sessions, give the instances an IAM role that can read
  and write your bucket.

## 2. Prepare every machine

```sh
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS,MODEL  # the instance store: "Amazon EC2 NVMe Instance Storage"
sudo mkfs.xfs -f /dev/nvme1n1                # XFS: a snapshot is restored by reflink, without a second copy on disk
sudo mkdir -p /mnt/nvme && sudo mount /dev/nvme1n1 /mnt/nvme
sudo mkdir -p /mnt/nvme/netsys /mnt/nvme/data-ssd /netsys /data-ssd
sudo mount --bind /mnt/nvme/netsys /netsys       # the lab server's /netsys/chenxu/... (Wikipedia)
sudo mount --bind /mnt/nvme/data-ssd /data-ssd   # and /data-ssd/chenxu/... (Amazon)
sudo mkdir -p /netsys/chenxu /data-ssd/chenxu && sudo chown ubuntu: /netsys/chenxu /data-ssd/chenxu
sudo apt-get update && sudo apt-get install -y rsync liburing2 libgomp1 zstd
```

- **Find the device with `lsblk` first.** On g6.4xlarge the root volume is usually `nvme0n1`
  and the instance store `nvme1n1`.
- **If the instance store is already mounted** (the Deep Learning AMI may mount it at
  `/opt/dlami/nvme`), unmount it before formatting it: `sudo umount /opt/dlami/nvme`.
- **Repeat these steps after an instance stops and starts.** The instance store comes back
  empty and unformatted, and the mounts are not kept across a reboot.

## 3. Build on the control machine

```sh
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519   # this machine's key: for the hosts (section 4) and GitHub
sudo apt-get install -y build-essential cmake git liburing-dev python3-numpy
mkdir -p ~/.local && curl -fsSL https://go.dev/dl/go1.24.X.linux-amd64.tar.gz | tar -C ~/.local -xz
echo 'export PATH=$HOME/.local/go/bin:/usr/local/cuda/bin:$PATH' >> ~/.bashrc && . ~/.bashrc
go version && nvcc --version && nvidia-smi   # Go 1.24 or newer: the Makefile sets GOTOOLCHAIN=local

git clone git@github.com:<owner>/RegionalReconfig.git ~/RegionalReconfig
cd ~/RegionalReconfig && git checkout <branch>
make CUDA=ON          # CMake prints "FusionANNS: CUDA backend = ON" and "io_uring backend = ON"
make test CUDA=ON     # optional, a few minutes: engine tests, Go tests with -race, end-to-end tests
```

- **Go:** replace `1.24.X` with a release from https://go.dev/dl/. Ubuntu's own Go package is
  too old.
- **A private repository:** add `~/.ssh/id_ed25519.pub` to it as a read-only deploy key
  (Settings → Deploy keys) before cloning.
- **Python:** the runners need nothing but `python3`, since PyYAML is vendored. numpy is for the
  data scripts (`scripts/data/query_file.py`).
- **Rebuild after every `git pull`:** the runners refuse binaries older than their sources.

## 4. Reach the hosts from the control machine

`run_cluster.py` logs in to every host without a prompt (`BatchMode`). Authorize the control
machine's key on each host from your own machine, which can log in to all of them:

```sh
ssh ubuntu@<control> cat .ssh/id_ed25519.pub > control.pub
for h in <host1> <host2> <host3>; do ssh ubuntu@$h 'cat >> ~/.ssh/authorized_keys' < control.pub; done
```

Never copy a private key off the machine it was made on.

Then, from the control machine, log in to each host once by its private address, which records
its host key. Also check that the copied binaries find their libraries there:

```sh
cd ~/RegionalReconfig
for h in 10.0.1.11 10.0.1.12; do      # every host's private address
  ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new ubuntu@$h true && echo "$h: ssh ok"
  rsync -a bin/rtier-agent engine/build/rtier_node ubuntu@$h:/tmp/rtier-check/
  ssh ubuntu@$h 'ldd /tmp/rtier-check/rtier_node /tmp/rtier-check/rtier-agent | grep "not found" || echo "libraries ok"'
done
```

## 5. Bring the data from the lab server

Wikipedia, with `W=/netsys/chenxu/work/wiki-c1024` and `D=/netsys/chenxu/data`:

| Where | What |
|---|---|
| the control machine | `$W/index/`: `meta.txt`, `pq_codebook.bin`, `pq_codes.bin`, `graph.hnsw` (and `rtier-build.json`, if the lab has one) |
| | `$W/partitions/` |
| | `$W/assign-gp-64.bin` and its `.json` |
| | `$D/wiki-queries.fbin` |
| | `$D/wiki-c1024-gt.ibin` and its `.rtier.json` |
| each initial node's host | `$W/snapshots/4n-<digest>/snapshot.json` and its own `n<i>/`: n1 on the first host of `Hosts.Nodes`, and so on |

- **No page file is needed anywhere** (`vectors_bucket.bin`) when every initial node starts on a
  snapshot. The nodes that join in a scale-out get raw vectors from their peers.
- **No base vectors either** (`wiki-c1024.fbin`). The stages open them only to build the index
  or the ground truth, and both are copied.
- **The assignment and the partitions travel with their records.** The control machine then
  neither runs KaMinPar nor cuts the partitions again.

The lab server sends to the control machine over SSH. Authorize the lab server's public key on
the control machine as in section 4 (`ssh-keygen` on the lab server first if it has none). Then,
on the lab server:

```sh
W=/netsys/chenxu/work/wiki-c1024; D=/netsys/chenxu/data; CTL=ubuntu@<control public address>
rsync -aRSz --no-implied-dirs --partial --ignore-missing-args \
    $W/index/meta.txt $W/index/pq_codebook.bin $W/index/pq_codes.bin $W/index/graph.hnsw $W/index/rtier-build.json \
    $W/partitions $W/assign-gp-64.bin $W/assign-gp-64.bin.json $D/wiki-queries.fbin $D/wiki-c1024-gt.ibin* $CTL:/
rsync -aRSz --no-implied-dirs --partial $W/snapshots $CTL:/
```

What the flags do:
- `-R` keeps the absolute paths.
- `--no-implied-dirs` leaves `/netsys` alone. Without it, rsync tries to set the times of that
  root-owned directory and ends with code 23.
- `-S` writes sparse files sparse, and `-z` keeps their holes off the wire. Without `-z`, rsync
  sends the holes as zeros.

Then, from the control machine, send each initial node's snapshot to its host:

```sh
S=/netsys/chenxu/work/wiki-c1024/snapshots/4n-<digest>   # the warmup run's log names it
HOSTS=(10.0.1.11 10.0.1.12 10.0.1.13 10.0.1.14)          # n1..n4, in the order of Hosts.Nodes
for i in 1 2 3 4; do rsync -aRSz --no-implied-dirs --partial $S/snapshot.json $S/n$i ubuntu@${HOSTS[i-1]}:/; done
```

For Amazon, the four snapshots do not fit on one instance store. Send each one from the lab
server straight to its host (authorize the lab server's key there too), or through S3.

To keep a session's data in S3, pack sparse files first, because S3 keeps no holes.
`--expected-size` is needed for a stream over 50 GB, and the apparent size is an upper bound:

```sh
for i in 1 2 3 4; do
  tar -C / -cSf - ${S#/}/snapshot.json ${S#/}/n$i | zstd -T0 |
    aws s3 cp - s3://<bucket>/wiki-snap-n$i.tar.zst --expected-size $(du -sb $S/n$i | cut -f1)
done
aws s3 cp s3://<bucket>/wiki-snap-n1.tar.zst - | zstd -d | tar -C / -xSf -    # next session, on n1's host
```

## 6. First: check that a warmup snapshot is reused

This check takes minutes. It runs on a small synthetic index (200,000 vectors, 2 nodes), on the
CPU, so it needs no GPU instance and no G quota. Its three configurations share one work
directory, `/netsys/chenxu/work/warmup-check`:

| Configuration | Where | What it does |
|---|---|---|
| `experiment.warmup-check.json` | the lab server | deploys the 2 nodes and saves their snapshot |
| `experiment.warmup-check-reuse.json` | the lab server | starts on the snapshot (`"RequireSnapshot": true`) and measures recall for 10 s at 50 queries/s |
| `experiment.warmup-check-reuse-cluster.json` | AWS | the same, with `"Hosts"` |

**On the lab server**, in the repository (`~/rtier.env` puts a `python3` with numpy first):

```sh
mkdir -p /netsys/chenxu/work/warmup-check/data
python3 engine/scripts/make_synthetic.py --n 200000 --nq 2000 --dim 64 --dtype uint8 \
    --out /netsys/chenxu/work/warmup-check/data/small
python3 scripts/run_local.py configs/experiment.warmup-check.json results/warmup-check/warmup
python3 scripts/run_local.py configs/experiment.warmup-check-reuse.json results/warmup-check/reuse
grep recall results/warmup-check/reuse/calibration.log
```

**On AWS**, use three instances of one CPU type, e.g. c7i.2xlarge (24 vCPUs in all, within the
Standard quota of 32), on plain Ubuntu 24.04. Follow sections 2 to 4 with these differences:
- **No instance store:** the data goes on the root volume. Run only
  `sudo mkdir -p /netsys/chenxu && sudo chown ubuntu: /netsys/chenxu` and the `apt-get` line.
- **The build:** `make CUDA=OFF` on the control machine.

Copy the work directory to the control machine, then each node's snapshot to its host:

```sh
W=/netsys/chenxu/work/warmup-check
rsync -aRSz --no-implied-dirs --partial $W ubuntu@<control public address>:/   # on the lab server
S=$(ls -d $W/snapshots/2n-*)                                                    # then on the control machine
rsync -aRSz --no-implied-dirs $S/snapshot.json $S/n1 ubuntu@<host1>:/
rsync -aRSz --no-implied-dirs $S/snapshot.json $S/n2 ubuntu@<host2>:/
```

On the control machine, set `Hosts.Nodes` in `configs/experiment.warmup-check-reuse-cluster.json`
to the two hosts' private addresses, n1's host first. Then run:

```sh
python3 scripts/run_cluster.py configs/experiment.warmup-check-reuse-cluster.json results/warmup-check/cluster
grep recall results/warmup-check/cluster/calibration.log
for h in <host1> <host2>; do ssh ubuntu@$h ls /netsys/chenxu/work/warmup-check/index; done
```

The check passes when all of these hold:
- **The nodes start on the snapshot:** the run prints `n1, n2: start on the warmup snapshot …`.
- **The run finishes:** it prints `saturation: served up to 50/s …`, then `results in …`.
- **The answers are the same:** the recall equals the lab server's reuse run.
- **No host got the page file:** neither listing shows `vectors_bucket.bin`, only `meta.txt`,
  `pq_codebook.bin`, `pq_codes.bin` and `graph.hnsw`.

With `"RequireSnapshot": true`, a run whose snapshot does not match stops before anything is
copied. The message says why (section 9).

## 7. Write the cluster experiments

Start from the lab server's configuration of the same experiment and change four things:

- **`"Hosts"`:** the nodes' hosts by private address, n1 first, logged in to as `ubuntu`:
  `{"Nodes": [...], "User": "ubuntu", "SSHOptions": ["-o", "StrictHostKeyChecking=accept-new"]}`.
- **`"GPUs": [0]`:** each host has one GPU.
- **`"NodeResources"`:** only `"ReadIOPSPerNode"` stays. The other keys emulate several
  machines on one, and `run_cluster.py` refuses them.
- **`"RequireSnapshot": true`** for runs that start on the snapshot.

Two things differ from the lab whatever you write:
- **CPUs:** a node has its host's 16 vCPUs, where the lab gave it 8 (`CPUsPerNode`).
- **Reads:** `"ReadIOPSPerNode"` caps each node's reads at the lab's budget. Without it, a node
  reads as fast as its own NVMe allows.

Keep what the snapshot's key is made of exactly as in the warmup run:
- the index;
- `"Partition"`;
- the `"Placement"` string: write it out (`"even-reversible-graph"`), since a missing key gives
  a different key;
- `"InitialNodes"`.

The 4-node capacity is `experiment.wiki-c1024-gpu-calibrate-4.json` with these changes:

```json
{
  "Comment": "4-node capacity on AWS, the nodes started on the warmup snapshot",
  "WorkDir": "/netsys/chenxu/work/wiki-c1024",
  "IndexDir": "/netsys/chenxu/work/wiki-c1024/index",
  "EngineBin": "engine/build",
  "GoBin": "bin",
  "Base": "/netsys/chenxu/data/wiki-c1024.fbin",
  "Queries": "/netsys/chenxu/data/wiki-queries.fbin",
  "GroundTruth": "/netsys/chenxu/data/wiki-c1024-gt.ibin",
  "Partition": {"Generator": "gp", "Partitions": 64, "KaMinPar": "/netsys/chenxu/tools/gp-build/gp_kaminpar", "Threads": 32},
  "BuildArgs": ["--pq-m", "64", "--threads", "64"],
  "Placement": "even-reversible-graph",
  "Strategy": "two-phase",
  "MetricsInterval": "500ms",
  "ReadyTimeoutSeconds": 3600,
  "NodeArgs": ["--workers", "8", "--max-nprobe", "256", "--max-rerank", "1000"],
  "NodeResources": {"ReadIOPSPerNode": 40000},
  "Nodes": 4,
  "InitialNodes": 4,
  "Protocol": "lazy",
  "TransferRateBytesPerSec": 0,
  "Backend": "gpu",
  "GPUs": [0],
  "Load": {"K": 10, "Arrivals": "poisson", "NProbe": 64, "N": 200},
  "Calibrate": {"Rates": [100, 200, 300, 400, 500, 600, 700, 800, 900], "SecondsPerRate": 30},
  "RequireSnapshot": true,
  "Hosts": {"Nodes": ["10.0.1.11", "10.0.1.12", "10.0.1.13", "10.0.1.14"], "User": "ubuntu",
            "SSHOptions": ["-o", "StrictHostKeyChecking=accept-new"]}
}
```

- **The 8-node capacity:** 8 nodes exist only after a scale-out, so measure them after one. Take
  the file above with these changes:
  - `"Nodes": 8`, and eight hosts (n1–n4 the snapshot hosts);
  - `"Protocol": "copy-then-flip"`;
  - `"Reconfigurations": [{"TriggerTimeSeconds": 0, "DataNodes": 8}]`.

  The calibration then scales out first, without load, and measures the cluster it leaves. Under
  `lazy` it is refused, because the new nodes would still be fetching their raw vectors.
- **The 4 → 8 runs:** take `experiment.wiki-c1024-gpu-2to4.json` with the four changes above,
  plus:
  - `"InitialNodes": 4` and `"Nodes": 8`, and eight hosts;
  - `"Reconfigurations": [{"TriggerTimeSeconds": 90, "DataNodes": 8}]`;
  - `"Rate"` and `"RateSteps"` in `"Load"`, set from the two capacities.

  Write one file per protocol (`"Protocol": "lazy"`, `"copy-then-flip"`).

Check every file before a run: `python3 scripts/experiment_config.py configs/<file>.json`.

## 8. Run the experiments

The order:
1. the warmup check (section 6);
2. the 4-node capacity;
3. the 8-node capacity;
4. the 4 → 8 runs.

Before each run, give every host a clean node state, as `scripts/run_one.sh` does on one machine:
remove the nodes' directories (the snapshots and the index stay) and drop the page cache. Then
run:

```sh
W=/netsys/chenxu/work/wiki-c1024
for h in 10.0.1.11 10.0.1.12 10.0.1.13 10.0.1.14; do   # every host of the run
  ssh ubuntu@$h "rm -rf $W/n[0-9]*; sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null"
done
cd ~/RegionalReconfig && mkdir -p results/aws
python3 scripts/run_cluster.py configs/experiment.wiki-c1024-aws-calibrate-4.json results/aws/calibrate-4 \
    2>&1 | tee results/aws/calibrate-4.log
```

What a run does:
1. Checks every host: SSH, rsync, writable directories, and the build's CPU and GPU against
   the host's.
2. Runs the stages on this machine. Their records match, so they are skipped.
3. Restores each initial node's snapshot on its host.
4. Copies the binaries, `config.yaml` and the index files.
5. Starts the controller here, then each node in order.
6. Runs the load and the reconfigurations.
7. Stops everything. A remote process stops with its SSH session, also when the script is
   interrupted.

A run leaves everything in its results directory on the control machine:
- **A capacity run:** `calibration.json` (one entry per rate: throughput, latency, recall),
  `calib-<rate>.csv`, and `calibration.log`, the load generator's output. The run's own output
  gives the saturation;
- **A run under load:** `latency.csv`, `timeline.svg`, `reconfigurations.json`;
- **Metrics:** `metrics.jsonl`, the nodes' `stats-n*.jsonl`, `cgroups.jsonl`;
- **Logs:** every process's log (`node-n*.log`, `agent-n*.log`, `controller.log`), and the
  copies (`sync-<host>.log`);
- **What ran:** `experiment.json`, `config.yaml`, `revision.txt` and `revision.diff`.

Compare runs with `python3 scripts/compare_runs.py results/aws/4to8/lazy results/aws/4to8/copy-then-flip --window 1 --out results/aws/4to8/compare`.
Copy `results/` off the control machine before it stops.

## 9. When something fails

| Message | Cause |
|---|---|
| `SSH must log in without a prompt` | the control machine's key is not authorized on the host, or `StrictHostKeyChecking=accept-new` is missing |
| `its CPU lacks …` | the control machine's CPU differs from the host's: use one instance type, or build with `-DFUSION_NATIVE=OFF` |
| `has no CUDA code for …` | the build's CUDA architectures miss a host's GPU (`-DCMAKE_CUDA_ARCHITECTURES`) |
| `… is not writable` | the data paths are missing on that host, or not owned by `ubuntu` (section 2) |
| `rsync to … failed (…, see sync-<host>.log)` | the host's disk is full, or rsync is missing there |
| the run starts `fusion_build`, `fusion_gt`, `make_gp_assignment.py` or `rtier_segment` | a file of section 5 is missing on the control machine or has another record: stop the run and copy it |
| `node-nX did not start on …` | see `node-nX.log`: a missing library (`ldd`), an index file missing at its path, the GPU |
| `nX did not register within 120 s` | see `agent-nX.log`: the security group drops the traffic between the instances, or `Hosts.Root` names an address the hosts cannot reach |
| `RequireSnapshot: no warmup snapshot …` | the host lacks `snapshot.json` or its `n<i>/` under the same path, or the index, the partitions, the `Placement` string or `InitialNodes` differ from the warmup's |
| `n<i> owns partitions … the snapshot … was made for …` | the hosts are in another order than at the warmup: n1 must be the first host |

## 10. Tear down

Copy the results off, keep what you need in S3, and terminate the instances. Their instance
stores go with them.

