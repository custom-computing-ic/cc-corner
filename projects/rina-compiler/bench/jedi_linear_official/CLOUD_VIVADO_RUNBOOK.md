# Cloud Vivado P&R Runbook — JEDI-linear p8×3f

How to get **post-place-and-route** metrics (LUTs, FFs, DSPs, Fmax/WNS) for the
two FPGA designs when you have no local or university Vivado. You rent a Linux
x86-64 machine in the cloud, run Vivado there for an hour or two, copy the
reports back, and shut it down.

## What you're running

A self-contained transfer bundle lives at:

```
~/Desktop/jedi_p8x3f_vivado_pnr.tgz
```

It untars to `vivado_pnr_bundle/` containing **two Vivado projects** for the
same trained model, plus a pure-stdlib report parser:

```
vivado_pnr_bundle/
  graphite_pipe/      design A — top module: jedi_linear_graphite
    build_vivado_prj.tcl
  alkaid_baseline/    design B — top module: model
    build_vivado_prj.tcl
  parse_vivado_reports.py
  README.md
```

Each `build_vivado_prj.tcl` runs the **whole flow** by itself — synth → opt →
place → phys_opt → route → all post-route reports — and resolves its own paths,
so you just `cd` into a project dir and source it.

### Key facts (do not skip)

| Fact | Value |
|---|---|
| Target part | `xcvu13p-flga2577-2-e` (UltraScale+ **VU13P**) |
| Same silicon as | Alveo **U250** (`xcu250`) |
| Licence tier | **Full/enterprise Vivado** — VU13P is **NOT** in the free WebPACK/ML tier |
| OS | **Linux x86-64 only** (Xilinx tools don't run on macOS/arm) |
| Vivado version | 2022.x or newer (bundle targeted 2025.1) |
| Clock constraint | 5.0 ns = **200 MHz**, out-of-context, identical for both designs |
| Route time | tens of minutes to ~2 h **per design** |
| RAM | **≥ 32 GB, ideally 64 GB** (combinational-heavy, deeply pipelined) |

Both projects use the same part, same clock, same OOC synth directives, so their
post-route numbers are **directly comparable**. That comparison is the whole
point of this run.

---

## Option A — AWS FPGA Developer AMI (recommended)

AWS publishes an **"FPGA Developer AMI"** on the Marketplace that ships Vivado
**pre-installed and licensed for FPGA development**. This removes the two hardest
steps (installing a ~100 GB toolchain and sourcing a licence). You do **not**
need an F1/F2 FPGA instance — those attach a physical FPGA and cost far more; we
only run place-and-route in software, so a plain RAM-heavy compute instance is
enough and much cheaper.

### A.1 Pick the AMI

1. AWS Console → **EC2 → Launch instance → Browse more AMIs → AWS Marketplace**.
2. Search **"FPGA Developer AMI"** (published by AWS/Xilinx). Pick the most recent
   version. Do **not** hardcode an AMI ID from this doc — IDs are region-specific
   and change per release; take the current one the Marketplace shows you.
3. Note the AMI's bundled Vivado version (shown in the listing; you'll confirm
   with `vivado -version` after boot).
4. The root volume needs headroom for tool temp + checkpoints — give it
   **≥ 100 GB gp3 EBS**.

### A.2 Pick an instance type (RAM is what matters)

We need RAM, not FPGA hardware. Good choices:

| Instance | vCPU | RAM | Notes |
|---|---|---|---|
| `z1d.2xlarge` | 8 | 64 GB | high clock speed, great for Vivado's mostly single-threaded router |
| `z1d.3xlarge` | 12 | 96 GB | more headroom |
| `r6i.2xlarge` / `r5.2xlarge` | 8 | 64 GB | memory-optimized, cheap |
| `r6i.4xlarge` | 16 | 128 GB | if you want to route both designs in parallel comfortably |
| `m5.4xlarge` | 16 | 64 GB | general purpose fallback |

Avoid anything under 32 GB — the router will get OOM-killed on a VU13P design.
`z1d`/`r`-family in the 64 GB range is the sweet spot. **F1/F2** instances also
work but are pointless here (pricier, and we never touch the on-board FPGA).

On-demand cost for these is roughly **$0.50–$2.00/hr**, and you pay **only while
the instance runs** — so a full two-design route typically costs a few dollars.

### A.3 Launch and connect

```bash
# from your Mac — key + public DNS come from the EC2 console
chmod 600 ~/Desktop/aws-fpga-key.pem
ssh -i ~/Desktop/aws-fpga-key.pem ec2-user@<INSTANCE_PUBLIC_DNS>
```

(The FPGA Developer AMI is Amazon-Linux based; default user is usually
`ec2-user`. If you chose an Ubuntu-based build, it's `ubuntu`.)

### A.4 Source Vivado and CONFIRM the licence covers VU13P

The AMI keeps Xilinx tools under `/opt/Xilinx` (or `/tools/Xilinx`). Find and
source the settings script, then check the version:

```bash
# locate the Vivado install and its settings64.sh
find /opt/Xilinx /tools/Xilinx -name settings64.sh 2>/dev/null | grep -i vivado

# source the one it finds, e.g.:
source /opt/Xilinx/Vivado/2024.1/settings64.sh
vivado -version          # confirm it's on PATH and note the version
```

> **CRITICAL licence sanity check — do this before a multi-hour route.**
> The AMI's bundled entitlement does not always cover every large part. Verify
> Vivado will actually open the **VU13P** part *before* you commit to routing:

```bash
vivado -mode batch -nojournal -nolog -source /dev/stdin <<'EOF'
if {[catch {create_project chk /tmp/chk -force -part xcvu13p-flga2577-2-e} e]} {
    puts "PART/LICENCE FAIL: $e"; exit 1
}
puts "PART OK: [get_property PART [current_project]]"
exit 0
EOF
```

If that prints `PART OK`, you're good. If it fails on licence/part, you must
supply your own Vivado licence that covers VU13P (see Option B, licence step) —
point `XILINXD_LICENSE_FILE` at it and re-test before continuing.

Then continue to the **[Step-by-step run](#step-by-step-run)** section below.

---

## Option B — generic x86 Linux VM + your own Vivado licence

Any x86-64 Linux box works — another cloud (GCP/Azure n2/e2 or D/E-series with
≥ 64 GB RAM), a lab server, or a university HPC node. The flow is identical to
Option A; you just do the install and licence yourself.

1. **Provision** a Linux x86-64 VM with **≥ 32 GB (ideally 64 GB) RAM** and
   **≥ 150 GB disk** (Vivado install ~100 GB + project output).
2. **Install Vivado** 2022.x or newer (2025.1 preferred). Download the unified
   installer from the Xilinx/AMD account portal and run it; select at least
   "Vivado" + the **UltraScale+** device family so VU13P is installed.
3. **Provide a licence covering `xcvu13p`.** A node-locked or floating full/
   enterprise licence — WebPACK will **not** work for this part. Point Vivado at it:

   ```bash
   export XILINXD_LICENSE_FILE=~/.Xilinx/vivado.lic     # or PORT@HOST for floating
   ```

4. **Source and verify** exactly as in A.4:

   ```bash
   source /path/to/Xilinx/Vivado/<ver>/settings64.sh
   vivado -version
   # run the same VU13P create_project sanity check from A.4
   ```

Then continue to the step-by-step run.

---

## Step-by-step run

Everything below is the same for Option A and Option B once Vivado is on PATH
and the VU13P sanity check passed.

### 1. Transfer the bundle to the instance

Small (~1 MB), so `scp` is simplest:

```bash
# from your Mac
scp -i ~/Desktop/aws-fpga-key.pem \
    ~/Desktop/jedi_p8x3f_vivado_pnr.tgz \
    ec2-user@<INSTANCE_PUBLIC_DNS>:~/
```

Or via S3 if scp is blocked by your network:

```bash
# from your Mac
aws s3 cp ~/Desktop/jedi_p8x3f_vivado_pnr.tgz s3://<your-bucket>/
# on the instance
aws s3 cp s3://<your-bucket>/jedi_p8x3f_vivado_pnr.tgz ~/
```

### 2. Untar

```bash
cd ~
tar xzf jedi_p8x3f_vivado_pnr.tgz
cd vivado_pnr_bundle
ls              # graphite_pipe  alkaid_baseline  parse_vivado_reports.py  README.md
```

### 3. Run both projects (as background jobs — routes are long)

Each design writes into its own `output_<top>/` dir, so they don't collide and
can run in parallel if you have the RAM (64 GB comfortably fits both; on 32 GB
run them **one at a time** to avoid OOM). Use `tmux` (or `nohup`) so the run
survives an SSH drop.

Parallel, with `tmux`:

```bash
tmux new -s pnr           # detach later with Ctrl-b then d; reattach: tmux attach -t pnr

# design A
( cd graphite_pipe   && vivado -mode batch -source build_vivado_prj.tcl -notrace ) \
    > ~/graphite.log 2>&1 &

# design B
( cd alkaid_baseline && vivado -mode batch -source build_vivado_prj.tcl -notrace ) \
    > ~/alkaid.log 2>&1 &

wait                       # blocks until both finish
```

Or with `nohup` (no tmux):

```bash
cd ~/vivado_pnr_bundle/graphite_pipe
nohup vivado -mode batch -source build_vivado_prj.tcl -notrace > ~/graphite.log 2>&1 &

cd ~/vivado_pnr_bundle/alkaid_baseline
nohup vivado -mode batch -source build_vivado_prj.tcl -notrace > ~/alkaid.log 2>&1 &

wait
```

Watch progress and RAM:

```bash
tail -f ~/graphite.log         # look for "route_design" then "Implementation complete"
free -g                        # keep an eye on available memory
```

Reports land in:

```
graphite_pipe/output_jedi_linear_graphite/reports/
alkaid_baseline/output_model/reports/
```

The headline files per design are `*_post_route_util.rpt` (LUT/FF/DSP) and
`*_post_route_timing.rpt` (WNS → Fmax); power/DRC/congestion reports are also
written.

### 4. Parse into a comparison JSON

The parser is pure stdlib Python 3 (no Xilinx / ML deps) — run it from the
bundle root:

```bash
cd ~/vivado_pnr_bundle
python parse_vivado_reports.py \
    graphite_pipe/output_jedi_linear_graphite \
    alkaid_baseline/output_model \
    --period 5.0 --json pnr_compare.json
```

It prints a CLB-LUT / FF / DSP / Fmax / WNS table and the post-route LUT ratio
between the two designs, and writes `pnr_compare.json`. (`--period 5.0` matches
the 200 MHz XDC constraint; achieved Fmax = 1000 / (5 − WNS) MHz, and WNS < 0
means it missed timing at 200 MHz.)

### 5. Download results to your Mac

```bash
# from your Mac — grab the JSON and both reports/ dirs
scp -i ~/Desktop/aws-fpga-key.pem \
    ec2-user@<INSTANCE_PUBLIC_DNS>:~/vivado_pnr_bundle/pnr_compare.json \
    ~/Desktop/

scp -i ~/Desktop/aws-fpga-key.pem -r \
    "ec2-user@<INSTANCE_PUBLIC_DNS>:~/vivado_pnr_bundle/graphite_pipe/output_jedi_linear_graphite/reports" \
    ~/Desktop/graphite_reports

scp -i ~/Desktop/aws-fpga-key.pem -r \
    "ec2-user@<INSTANCE_PUBLIC_DNS>:~/vivado_pnr_bundle/alkaid_baseline/output_model/reports" \
    ~/Desktop/alkaid_reports
```

### 6. TERMINATE the instance (stop paying)

You are billed per second the instance runs. As soon as the files are safely on
your Mac:

```bash
# on the instance (optional tidy) then, from your Mac or the console:
aws ec2 terminate-instances --instance-ids <INSTANCE_ID>
```

Or EC2 Console → select instance → **Instance state → Terminate**. Terminating
also deletes the (billed) EBS root volume. **Double-check the instance shows
`terminated`** — a forgotten 64 GB instance left running is the single most
expensive mistake here.

---

## Cost / time estimate

| Item | Estimate |
|---|---|
| Instance (`z1d.2xlarge` / `r6i.2xlarge`, 64 GB) on-demand | ~$0.50–$2.00 / hr |
| Route time, per design | ~30 min – 2 h |
| Both designs (parallel on 64 GB, or serial) | ~1–4 h wall-clock |
| Total spend for one full run | typically **a few dollars** |

Tip: a Spot instance is cheaper still, but Spot can be reclaimed mid-route and
lose hours of work — use on-demand for a single, uninterrupted run.

## Gotchas

- **RAM OOM kills the router.** VU13P is huge. Under 32 GB, `route_design` gets
  OOM-killed (often silently — the log just stops). Use ≥ 64 GB, or route the two
  designs **serially** rather than in parallel. Watch `free -g` during the run.
- **Licence / part mismatch.** WebPACK does **not** cover `xcvu13p`. Always run
  the A.4 create-project sanity check first — a licence failure after a 2-hour
  place is a wasted 2 hours (and wasted $).
- **Long routes look hung but aren't.** `route_design -directive
  NoTimingRelaxation` can sit for a long time with little log output. Confirm
  it's alive with `top`/`free` before assuming it's stuck.
- **SSH drops kill foreground jobs.** Always run under `tmux` or `nohup` so a
  dropped connection doesn't abort the flow.
- **Forgetting to terminate.** The instance keeps billing after your run
  finishes. Terminate it and verify the state.
- **Disk.** Checkpoints + reports need room; give the root volume ≥ 100 GB.

## Note on the yosys cross-check

The yosys post-**synthesis** LUT counts already measured locally are a useful
board-free / licence-free sanity check on relative area, but they are **not** a
substitute for these post-**route** numbers — only place-and-route gives real
mapped LUT/FF/DSP utilization and achieved Fmax on the actual VU13P fabric.
