# Load and Evaluate Saved Models

## Quick Start

The script `load_and_eval_pt.py` loads a trained model checkpoint (.pt file) and runs inference/evaluation on new images.

### Smoke Test (verify checkpoint loads)

```powershell
# Activate venv
.\testenv\Scripts\Activate.ps1

# Run smoke test (no data evaluation, just verify loading)
python scripts\load_and_eval_pt.py --model experiments\lag\ae\fold_0\checkpoints\model.pt
```

Expected output:
```
Smoke test output keys: ['x_hat', 'z', 'en_features', 'de_features']
No data_dir provided; exiting after smoke test.
```

### Evaluate on Custom Images

Point `--data_dir` to a folder containing images. The script will:
- Load all images recursively (supports .png, .jpg, .jpeg, .tiff, .bmp)
- Run reconstruction through the autoencoder
- Save input/reconstruction pairs as PNG files
- Save MSE (reconstruction error) per image to a CSV

```powershell
python scripts\load_and_eval_pt.py `
    --model experiments\lag\ae\fold_0\checkpoints\model.pt `
    --data_dir C:\path\to\your\images `
    --out_dir recon_results `
    --device cuda `
    --grayscale
```

**Options:**
- `--model`: Path to the .pt checkpoint file (required)
- `--data_dir`: Folder with test images (optional; omit for smoke test only)
- `--out_dir`: Where to save reconstruction outputs and CSV (default: `recon_results`)
- `--device`: `cpu` or `cuda` (default: `cpu`)
- `--batch_size`: Batch size for inference (default: 32)
- `--grayscale`: Convert RGB images to grayscale (use this if model expects 1-channel input)

### Output

The script creates:
1. **`<out_dir>/reconstruction_errors.csv`** - MSE per image (columns: `path`, `mse`)
2. **`<out_dir>/<image_stem>_in.png`** - Input image (resized to 64×64, normalized)
3. **`<out_dir>/<image_stem>_recon.png`** - Reconstructed image

Higher MSE indicates higher anomaly score (poor reconstruction = likely anomaly).

## Using Different Checkpoints

### Find available checkpoints
```powershell
# List all .pt files
Get-ChildItem -Path experiments -Recurse -Filter *.pt | Select-Object FullName
```

Current checkpoints in the repo:
- `experiments\lag\ae\fold_0\checkpoints\model.pt` (AutoEncoder for LAG dataset, 64×64 grayscale)

### Model Architecture Notes

The script builds the model using the default options from `experiments/lag/ae/fold_0/train_options.txt`:
- Input size: 64×64
- Channels: 1 (grayscale)
- Base width: 16
- Latent size: 8

If you trained a model with different architecture settings, you'll need to modify `build_model_from_options()` in the script to match those settings.

## Troubleshooting

**Import errors:** Make sure to run from repo root with venv activated.

**Size mismatch:** The model expects 64×64 images. The script auto-resizes, but if you get tensor shape errors, check the `input_size` in `build_model_from_options()`.

**Channel mismatch:** The LAG model uses 1-channel grayscale. Use `--grayscale` flag if your images are RGB.

**CUDA out of memory:** Reduce `--batch_size` or use `--device cpu`.
