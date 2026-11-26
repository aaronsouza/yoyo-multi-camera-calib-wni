# Running VGGT on the GPU VM

A fresh project. Nothing here changes any other project on the VM. The clicker
needs a display, so clicking stays on the Windows machine; the VM only runs VGGT.

## 1. Copy and unpack

```bash
scp groundmap_vm.zip USER@VM:~/            # from the Windows machine
mkdir ~/groundmap && cd ~/groundmap && unzip ~/groundmap_vm.zip
```

## 2. Create the environment (once)

```bash
bash vm/setup.sh
```

This makes `.venv`, installs PyTorch (CUDA 13.0 wheels by default) and clones VGGT
into `third_party/vggt`. If the CUDA check at the end fails:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash vm/setup.sh
```

## 3. Run

```bash
bash vm/run_all.sh                                # downloads facebook/VGGT-1B (about 5 GB) if not cached
bash vm/run_all.sh --weights /path/to/model.pt    # or reuse weights already on the VM (only read)
```

To find existing weights: `find / -name "model.pt" -size +3G 2>/dev/null`, or look in
`~/.cache/huggingface/hub` (a cached `facebook/VGGT-1B` is found automatically).

Check the licence of the checkpoint before work use.

## 4. Copy back

```bash
scp USER@VM:~/groundmap/out/vggt/vggt_raw.npz  out/vggt/      # into the Windows project
python -m groundmap.cli vggt-score                            # on Windows, repeat after fixing clicks
```

VGGT does not need to run again after clicks change. It does after `distort` is re-run
(the scorer checks the image hashes and says so).

## What the score means

Every match is left out in turn, together with its neighbours (1.5 tiles), and predicted three ways: from the other clicks alone,
from VGGT alone, and from clicks guided softly by VGGT. VGGT **passes** only if,
compared with clicks alone, the guided version has no higher median or 90th percentile, lowers at
least one of them by more than 0.05 tile, is clearly worse (> 0.05) on at most 25 % of the testable
matches, and is not clearly worse on the unused check points. With fewer than 5 testable matches the
result is UNDECIDED. Scoring never changes the clicks or the map.
`out/vggt/floor_grid_<camera>.jpg` shows VGGT's floor on each frame for a visual check.
