import time
import torch
import numpy as np
from torchvision import transforms
import os
from sklearn import metrics

from utils.base_worker import BaseWorker
from utils.util import AverageMeter
import matplotlib
from PIL import Image as PILImage
import csv


class GanomalyWorker(BaseWorker):
    def __init__(self, opt):
        super(GanomalyWorker, self).__init__(opt)

    def set_optimizer(self):
        self.optimizer_g = torch.optim.Adam(self.net.netg.parameters(), self.opt.train['lr'],
                                            weight_decay=self.opt.train['weight_decay'])
        self.optimizer_d = torch.optim.Adam(self.net.netd.parameters(), self.opt.train['lr'],
                                            weight_decay=self.opt.train['weight_decay'])

    def train_epoch(self):
        self.net.train()

        g_losses, adv_losses, rec_losses, enc_losses, d_losses = \
            AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()

        for idx_batch, data_batch in enumerate(self.train_loader):
            img = data_batch['img']
            img = img.to(self.device)

            net_out = self.net(img, test=False)

            loss_g, loss_adv, loss_rec, loss_enc = self.criterion(img, net_out, mode='g')
            self.optimizer_g.zero_grad()
            loss_g.backward(retain_graph=True)
            self.optimizer_g.step()

            loss_d = self.criterion(img, net_out, mode='d')
            self.optimizer_d.zero_grad()
            loss_d.backward()
            self.optimizer_d.step()

            bs = img.size(0)
            g_losses.update(loss_g.item(), bs)
            adv_losses.update(loss_adv, bs)
            rec_losses.update(loss_rec, bs)
            enc_losses.update(loss_enc, bs)
            d_losses.update(loss_d.item(), bs)
        return g_losses.avg, adv_losses.avg, rec_losses.avg, enc_losses.avg, d_losses.avg

    def run_train(self):
        num_epochs = self.opt.train['epochs']
        print("=> Initial learning rate: {:g}".format(self.opt.train['lr']))
        t0 = time.time()
        for epoch in range(1, num_epochs + 1):
            g_loss, adv_loss, recon_loss, enc_loss, d_loss = self.train_epoch()
            self.logger.log(step=epoch, data={"train/g_loss": g_loss,
                                              "train/adv_loss": adv_loss,
                                              "train/recon_loss": recon_loss,
                                              "train/enc_loss": enc_loss,
                                              "train/d_loss": d_loss})

            if d_loss < 1e-5:
                self.net.reinit_d()
                print('=> Reloading net d in Epoch {}.'.format(epoch))

            if epoch == 1 or epoch % self.opt.train['eval_freq'] == 0:
                eval_results = self.evaluate()

                t = time.time() - t0
                print("Epoch[{:3d}/{:3d}]  Time:{:.1f}s  g_loss:{:.5f}  adv_loss:{:.5f}  recon_loss:{:.5f}  "
                      "enc_loss:{:.5f}  d_loss:{:.5f}".format(epoch, num_epochs, t, g_loss, adv_loss, recon_loss,
                                                              enc_loss, d_loss), end="  |  ")

                keys = list(eval_results.keys())
                for key in keys:
                    print(key+": {:.4f}".format(eval_results[key]), end="  ")
                    eval_results["val/"+key] = eval_results.pop(key)
                print()

                self.logger.log(step=epoch, data=eval_results)
                t0 = time.time()

        self.save_checkpoint()
        self.logger.finish()

    def evaluate(self):
        self.net.train()

        test_imgs, test_imgs_hat, test_scores, test_score_maps, test_names, test_labels, test_masks = \
            [], [], [], [], [], [], []
        test_scores, test_labels = [], []
        with torch.no_grad():
            for idx_batch, data_batch in enumerate(self.test_loader):
                # test batch_size=1
                img, label, name = data_batch['img'], data_batch['label'], data_batch['name']
                img = img.to(self.device)

                net_out = self.net(img)

                anomaly_score = self.criterion(img, net_out, anomaly_score=True)

                test_scores.append(anomaly_score.cpu())
                test_labels.append(label.item())

                if self.opt.test['save_flag']:
                    img_hat = net_out['x_hat']
                    test_names.append(name)
                    test_imgs.append(img.cpu())
                    test_imgs_hat.append(img_hat.cpu())

        test_scores = torch.cat(test_scores, dim=0).numpy()  # N
        test_labels = np.array(test_labels)
        auc = metrics.roc_auc_score(test_labels, test_scores)
        ap = metrics.average_precision_score(test_labels, test_scores)
        results = {'AUC': auc, "AP": ap}

        if self.opt.test['save_flag']:
            # Concatenate original and reconstructed images
            test_imgs = torch.cat(test_imgs, dim=0)
            test_imgs_hat = torch.cat(test_imgs_hat, dim=0)

            # map from [-1,1] to [0,1]
            test_imgs = (test_imgs + 1) / 2
            test_imgs = torch.clamp(test_imgs, min=0, max=1)
            test_imgs_hat = (test_imgs_hat + 1) / 2
            test_imgs_hat = torch.clamp(test_imgs_hat, min=0, max=1)

            separate_dir = os.path.join(self.opt.test['save_dir'], 'vis', 'separate')
            if not os.path.exists(separate_dir):
                os.makedirs(separate_dir)


            # Optionally compute an automatic global threshold based on normal images' diff distribution
            auto_mode = self.opt.test.get('auto_threshold', None)
            auto_percentile = float(self.opt.test.get('auto_threshold_percentile', 95.0))
            if auto_mode is not None and auto_mode.lower() == 'norm_percentile':
                # compute per-pixel diff_mag for normal images only (labels == 0)
                normals_idx = [i for i, lab in enumerate(test_labels) if lab == 0]
                if len(normals_idx) > 0:
                    vals = []
                    for i in normals_idx:
                        # per-image diff magnitude (RMS across channels) -- recompute from tensors
                        orig = test_imgs[i]
                        rec = test_imgs_hat[i]
                        d = torch.abs(orig - rec)
                        if d.dim() == 3:
                            dmag = torch.sqrt((d ** 2).mean(dim=0))
                        else:
                            dmag = d
                        vals.append(dmag.view(-1).cpu().numpy())
                    all_vals = np.concatenate(vals, axis=0)
                    # percentile
                    pct = float(np.percentile(all_vals, auto_percentile))
                    if pct <= 0:
                        pct = threshold
                    threshold = float(pct)
                    print(f"=> Auto threshold (norm_percentile={auto_percentile}) = {threshold:.4f}")
                else:
                    print('=> Auto threshold requested but no normal images found; using default threshold')

            mask_stats = []

            for i in range(test_imgs_hat.size(0)):
                name = test_names[i][0]
                img_hat = test_imgs_hat[i]
                orig_img = test_imgs[i]
                label = test_labels[i]

                diff = torch.abs(orig_img - img_hat)

                if diff.dim() == 3:
                    diff_mag = torch.sqrt((diff ** 2).mean(dim=0))
                else:
                    diff_mag = diff

                mask = (diff_mag > threshold)

                percent = float(mask.to(torch.float32).mean().item())
                mask_stats.append((name, int(label), percent))

                orig_vis = transforms.ToPILImage()(orig_img)
                rec_vis = transforms.ToPILImage()(img_hat)

                diff_vis_tensor = diff_mag.clamp(0, 1)  # HxW
                diff_np = (diff_vis_tensor.cpu().numpy())

                try:
                    cmap = matplotlib.cm.get_cmap('jet')
                    heatmap_rgb = (cmap(diff_np)[:, :, :3] * 255).astype('uint8')
                    diff_vis = PILImage.fromarray(heatmap_rgb)
                except Exception:
                    # fallback to grayscale visualization
                    diff_vis = transforms.ToPILImage()(diff_vis_tensor.unsqueeze(0).clamp(0, 1))

                # create colored overlay: red mask over original
                # Ensure original is RGB for overlay
                orig_rgb = orig_vis.convert('RGB')
                mask_uint8 = (mask.to(torch.uint8) * 255).cpu().numpy()
                mask_img = PILImage.fromarray(mask_uint8).convert('L')
                # Make an RGBA red overlay where mask is true
                red_overlay = PILImage.new('RGBA', orig_rgb.size, (255, 0, 0, 0))
                overlay_pixels = red_overlay.load()
                mask_pixels = mask_img.load()
                w, h = orig_rgb.size
                for yy in range(h):
                    for xx in range(w):
                        if mask_pixels[xx, yy] > 0:
                            # semi-transparent red
                            overlay_pixels[xx, yy] = (255, 0, 0, 160)

                orig_rgba = orig_rgb.convert('RGBA')
                composite = PILImage.alpha_composite(orig_rgba, red_overlay).convert('RGB')

                base = os.path.join(separate_dir, str(label) + "_" + name)
                orig_path = base + "_orig.png"
                rec_path = base + "_rec.png"
                diff_path = base + "_diff.png"
                mask_path = base + "_mask.png"
                overlay_path = base + "_overlay.png"

                orig_vis.save(orig_path)
                rec_vis.save(rec_path)
                diff_vis.save(diff_path)
                mask_img.convert('RGB').save(mask_path)
                composite.save(overlay_path)

            try:
                stats_path = os.path.join(self.opt.test['save_dir'], 'mask_stats.csv')
                with open(stats_path, 'w', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(['name', 'label', 'percent_above_threshold'])
                    for row in mask_stats:
                        writer.writerow(row)
            except Exception:
                pass

        return results
