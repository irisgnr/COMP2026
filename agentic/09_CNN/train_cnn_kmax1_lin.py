"""
CNN on EXACTLY the information field-level MCLMC uses (../06_statistics/field_level_camels.py):
the 2D Fourier modes of the LINEAR (not log) projected density with |k| < 1 h/Mpc, including the
k = 0 mode (the slab's mean density).

Why a new filter: cosmo_CNN.py's "log-density" filter cuts the log10 map at k_max, and the log mixes
small-scale structure into the large-scale modes; its "linear" filter uses a Gaussian kernel, which
keeps some modes above k_max and damps those just below it. Here the raw map is cut sharply at
k_max and fed to the network as is (no log, so negative pixels from ringing are harmless).

Run in the env that has torch (NN2):  python train_cnn_kmax1_lin.py
Writes cosmo_cnn_kmax1_lin.pt (reloaded if it exists) and cnn_kmax1_lin_predictions.npz.
"""
import numpy as np
import torch
import torch.nn.functional as tnf

import cosmo_CNN as C

KMAX = 1.0


def sharp_linear(m, idx, mask):
    """Raw maps m[idx] / 1e10 -> keep only Fourier modes with |k| < KMAX -> 128x128, float32."""
    out = np.empty((len(idx), 1, 128, 128), dtype=np.float32)
    for i in range(0, len(idx), C.CHUNK):
        c = np.asarray(m[idx[i:i + C.CHUNK]], dtype=np.float64) / 1e10
        sm = np.fft.ifft2(np.fft.fft2(c) * mask).real
        out[i:i + len(c)] = tnf.avg_pool2d(torch.from_numpy(sm).float()[:, None], 2).numpy()
    return out


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = C.load_data(device)
    n = np.fft.fftfreq(256) * 256
    kgrid = np.sqrt(n[:, None] ** 2 + n[None, :] ** 2) * C.K_F
    mask = (kgrid < KMAX).astype(np.float64)
    print(f"sharp linear-density filter: {int(mask.sum())} Fourier modes with |k| < {KMAX:g} h/Mpc "
          "(full plane, incl. k = 0)", flush=True)

    raw = {name: sharp_linear(mm, idx, mask) for name, mm, idx in
           [("train", d.maps, d.train_idx), ("val", d.maps, d.val_idx), ("test", d.maps, d.test_idx),
            ("cv", d.maps_cv, np.arange(len(d.maps_cv)))]}
    mu, sd = raw["train"].mean(), raw["train"].std()          # training maps only
    X = {k: torch.from_numpy(((v - mu) / sd).astype(np.float16)) for k, v in raw.items()}
    print(f"standardized with training mean {mu:.4f}, std {sd:.4f}", flush=True)

    net, _ = C.train_cnn(X["train"], d.Y_train, X["val"], d.Y_val,
                         C.HERE / f"cosmo_cnn_kmax{KMAX:g}_lin.pt", device)

    m, s = C.predict_net(net, X["test"], device)
    pred, sig = d.denorm(m), s * d.y_span
    rmse = np.sqrt(np.mean((pred - d.truth_test) ** 2, axis=0))
    cover = np.mean(np.abs(pred - d.truth_test) < sig, axis=0)
    print(f"test set: RMSE Om {rmse[0]:.4f}  s8 {rmse[1]:.4f} | truth within 1 sigma {cover[0]:.0%} {cover[1]:.0%}"
          f" | mean predicted sigma Om {sig[:, 0].mean():.4f} s8 {sig[:, 1].mean():.4f}")

    mc, sc = C.predict_net(net, X["cv"], device)
    pred_cv, sig_cv = d.denorm(mc), sc * d.y_span
    print(f"CV set ({len(pred_cv)} maps at Om = {d.fid[0]}, s8 = {d.fid[1]}): mean prediction "
          f"Om {pred_cv[:, 0].mean():.4f} s8 {pred_cv[:, 1].mean():.4f} | scatter Om {pred_cv[:, 0].std():.4f} "
          f"s8 {pred_cv[:, 1].std():.4f} | mean predicted sigma Om {sig_cv[:, 0].mean():.4f} "
          f"s8 {sig_cv[:, 1].mean():.4f}")
    print("CV simulation 0, map 0: Om {:.3f} +- {:.3f}, s8 {:.3f} +- {:.3f}".format(
        pred_cv[0, 0], sig_cv[0, 0], pred_cv[0, 1], sig_cv[0, 1]))
    np.savez(C.HERE / "cnn_kmax1_lin_predictions.npz", pred_test=pred, sig_test=sig, truth_test=d.truth_test,
             pred_cv=pred_cv, sig_cv=sig_cv)
    print("saved cnn_kmax1_lin_predictions.npz")
