import argparse
import csv
import sys
from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from torch.utils.data import Dataset, DataLoader

# Add repo root and reconstruction folder to sys.path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "reconstruction"))

from reconstruction.networks.ae import AE


class ImageFolderPlain(Dataset):
    """Simple dataset that lists all images in a folder (no class subfolders required)."""
    def __init__(self, root, transform=None, exts=None):
        self.root = Path(root)
        if exts is None:
            exts = ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']
        self.paths = [p for p in self.root.rglob('*') if p.suffix.lower() in exts]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert('RGB')
        if self.transform:
            img_t = self.transform(img)
        else:
            img_t = transforms.ToTensor()(img)
        return img_t, str(p)


def _parse_train_options_file(opts_path):
    """Parse a train_options.txt saved by the training Options.save_options().
    Returns a dict of model options if found, otherwise empty dict.
    """
    opts = {}
    if not Path(opts_path).exists():
        return opts

    with open(opts_path, 'r') as f:
        lines = f.readlines()

    in_model_section = False
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('--------') and 'model' in line:
            in_model_section = True
            continue
        if in_model_section:
            if line.startswith('--------'):
                break
            # expecting lines like: name = 'ae'  or ls = 8
            if '=' in line:
                k, v = line.split('=', 1)
                k = k.strip()
                v = v.strip()
                # try to eval the repr value
                try:
                    val = eval(v)
                except Exception:
                    val = v.strip("'\" ")
                opts[k] = val
    return opts


def _get_model_class_by_name(name):
    """Map a model name to a network class. Returns the class (callable) or None."""
    name = (name or '').lower()
    # direct mappings
    if name == 'ae' or name.startswith('ae'):
        return AE
    try:
        if name == 'aeu':
            from reconstruction.networks.aeu import AEU
            return AEU
        if name == 'memae' or name == 'mem_ae' or 'memae' in name:
            from reconstruction.networks.mem_ae import MemAE
            return MemAE
        if name == 'ganomaly':
            from reconstruction.networks.ganomaly import Ganomaly
            return Ganomaly
        if name == 'constrained-ae' or name == 'constrained_ae':
            from reconstruction.networks.constrained_ae import ConstrainedAE
            return ConstrainedAE
        if 'vae' in name:
            from reconstruction.networks.vae import VAE
            return VAE
    except Exception:
        # module/class may not exist; fallthrough to default
        return None
    return None


def build_model_from_options(model_path, model_name=None, extra_opts=None):
    """Build a model instance based on provided options.

    Resolution order for options:
    1. explicit `extra_opts` dict passed in
    2. parse train_options.txt located near the checkpoint (if present)
    3. fallback defaults (same as previous behavior)
    """
    # defaults (same as before)
    defaults = dict(
        input_size=64,
        in_c=1,
        base_width=16,
        expansion=1,
        hidden_num=1024,
        ls=8,
        en_depth=1,
        de_depth=1,
    )

    opts = dict(defaults)
    # start with extra_opts
    if extra_opts:
        opts.update(extra_opts)

    # try to find train_options.txt relative to the model checkpoint
    if model_path is not None:
        p = Path(model_path).resolve()
        # look up to 4 levels for train_options.txt
        for parent in [p.parent, p.parent.parent, p.parent.parent.parent, p.parent.parent.parent.parent]:
            if parent is None:
                continue
            cand = parent / 'train_options.txt'
            if cand.exists():
                parsed = _parse_train_options_file(cand)
                # parsed keys likely are 'name', 'in_c', 'input_size', etc.
                opts.update(parsed)
                break

    # override model name if provided explicitly
    mname = model_name or opts.get('name')

    # map to class
    ModelClass = _get_model_class_by_name(mname) or AE

    # prepare constructor kwargs - translate keys to expected arg names
    ctor_kwargs = dict(
        input_size=int(opts.get('input_size', opts.get('input_size', defaults['input_size']))),
        in_planes=int(opts.get('in_c', opts.get('in_c', defaults['in_c']))),
        base_width=int(opts.get('base_width', defaults['base_width'])),
        expansion=int(opts.get('expansion', defaults['expansion'])),
        mid_num=int(opts.get('hidden_num', opts.get('mid_num', defaults['hidden_num']))),
        latent_size=int(opts.get('ls', opts.get('latent_size', defaults['ls']))),
        en_num_layers=int(opts.get('en_depth', defaults['en_depth'])),
        de_num_layers=int(opts.get('de_depth', defaults['de_depth'])),
    )

    # instantiate model (most model classes accept these kwargs)
    try:
        model = ModelClass(**ctor_kwargs)
    except TypeError:
        # fallback: try AE signature explicitly
        model = AE(input_size=ctor_kwargs['input_size'], in_planes=ctor_kwargs['in_planes'],
                   base_width=ctor_kwargs['base_width'], expansion=ctor_kwargs['expansion'],
                   mid_num=ctor_kwargs['mid_num'], latent_size=ctor_kwargs['latent_size'],
                   en_num_layers=ctor_kwargs['en_num_layers'], de_num_layers=ctor_kwargs['de_num_layers'])

    return model


def main():
    parser = argparse.ArgumentParser(description='Load .pt checkpoint and run reconstruction on images')
    parser.add_argument('--model', required=True, help='Path to model .pt file')
    parser.add_argument('--data_dir', required=False, help='Folder with images to evaluate (optional)')
    parser.add_argument('--out_dir', default='recon_results', help='Where to save reconstructions and csv')
    parser.add_argument('--device', default='cpu', help='cpu or cuda')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--grayscale', action='store_true', help='Convert input images to grayscale (1 channel)')
    parser.add_argument('--epsilon', type=float, default=25.0,
                        help='Pixel difference threshold (0-255) for binary mask')
    parser.add_argument('--model-name', type=str, default=None, help='Optional: override model name (ae, memae, aeu, ganomaly, etc)')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')

    # Build model and load checkpoint
    model = build_model_from_options(args.model, model_name=args.model_name)
    state = torch.load(args.model, map_location='cpu')

    # helper: extract a state_dict if the checkpoint is a wrapper dict
    def _extract_state_dict(ckpt):
        if isinstance(ckpt, dict):
            # Common keys that may hold the state dict
            for k in ['state_dict', 'model_state_dict', 'net', 'model']:
                if k in ckpt and isinstance(ckpt[k], dict):
                    return ckpt[k]
            # some checkpoints save the state dict at top-level but with prefixed keys
            # otherwise assume ckpt itself is the state dict
            return ckpt
        return ckpt

    state_dict = _extract_state_dict(state)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        # try strict=False to allow minor mismatches
        model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    # quick smoke test with a dummy input
    with torch.no_grad():
        dummy = torch.zeros((1, 1, 64, 64)).to(device)
        out = model(dummy)
        print('Smoke test output keys:', list(out.keys()))

    if args.data_dir is None:
        print('No data_dir provided; exiting after smoke test.')
        return

    # prepare transforms
    tfrms = []
    from torchvision.transforms import Resize, ToTensor, Normalize, Grayscale
    if args.grayscale:
        tfrms.append(Grayscale(num_output_channels=1))
    tfrms.append(Resize((64, 64)))
    tfrms.append(ToTensor())
    # use channel-appropriate normalization
    if args.grayscale:
        tfrms.append(Normalize(mean=[0.5], std=[0.5]))
    else:
        tfrms.append(Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
    transform = transforms.Compose(tfrms)

    ds = ImageFolderPlain(args.data_dir, transform=transform)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'reconstruction_errors.csv'

    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['path', 'mse'])

        with torch.no_grad():
            for batch in dl:
                x, paths = batch
                # ensure channel dims match model (model expects 1 channel)
                if args.grayscale:
                    # x already 1-channel
                    pass
                else:
                    # convert RGB to grayscale by averaging if model in_c==1
                    if x.shape[1] == 3:
                        x = x.mean(dim=1, keepdim=True)
                x = x.to(device)
                out = model(x)
                x_hat = out['x_hat']
                # compute MSE per image
                mse = torch.mean((x - x_hat) ** 2, dim=[1, 2, 3]).cpu().numpy()

                # save reconstructions side-by-side
                x_np = ((x.cpu().numpy() * 0.5) + 0.5)  # un-normalize
                xhat_np = ((x_hat.cpu().numpy() * 0.5) + 0.5)
                for i, p in enumerate(paths):
                    img_in = (x_np[i, 0] * 255).astype('uint8')
                    img_out = (xhat_np[i, 0] * 255).astype('uint8')
                    from PIL import Image
                    in_img = Image.fromarray(img_in)
                    out_img = Image.fromarray(img_out)
                    # save both (grayscale) and also keep color originals/overlays
                    stem = Path(p).stem
                    in_img.save(out_dir / (stem + '_in.png'))
                    out_img.save(out_dir / (stem + '_recon.png'))

                    # save original color input (resized to match transform) and a color recon
                    # determine H,W from arrays
                    h, w = img_in.shape[0], img_in.shape[1]
                    try:
                        orig_pil = Image.open(p).convert('RGB').resize((w, h))
                        orig_pil.save(out_dir / (stem + '_in_color.png'))
                        orig_np = np.array(orig_pil).astype('uint8')
                    except Exception:
                        orig_np = None

                    # save recon as RGB by repeating the grayscale channel
                    recon_rgb = np.stack([img_out, img_out, img_out], axis=2)
                    Image.fromarray(recon_rgb).save(out_dir / (stem + '_recon_rgb.png'))
                    # compute pixel-wise absolute difference and binary mask
                    # use a signed int type to avoid underflow when subtracting
                    diff = (img_in.astype('int16') - img_out.astype('int16'))
                    absdiff = np.abs(diff).astype('uint8')
                    # threshold: pixels with absdiff > epsilon become white (255), else black (0)
                    mask = (absdiff > args.epsilon).astype('uint8') * 255
                    mask_img = Image.fromarray(mask)
                    mask_img.save(out_dir / (stem + '_mask.png'))
                    writer.writerow([p, float(mse[i])])

    print('Done. Results saved to', out_dir)


if __name__ == '__main__':
    main()
