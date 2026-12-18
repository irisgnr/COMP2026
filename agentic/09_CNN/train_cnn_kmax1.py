"""
Train the log-density-filtered CNN at k_max = 1 h/Mpc (same recipe as the k_max = 2, 4, 8 CNNs of
cosmo_CNN.py section 5) and save its predictions on the test set and the CV set, for the comparison
with field-level MCLMC (../06_statistics/field_level_camels.py, which uses the same |k| <= 1 modes).

Run in the env that has torch (NN2):  python train_cnn_kmax1.py
Writes cosmo_cnn_kmax1.pt (reloaded if it exists) and cnn_kmax1_predictions.npz.
"""
import numpy as np
import torch

import cosmo_CNN as C

KMAX = 1.0

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = C.load_data(device)
    print(f"CNN with log-density k_max = {KMAX:g} h/Mpc", flush=True)
    net, _ = C.train_cnn(C.lowpass(d.X_train, KMAX), d.Y_train, C.lowpass(d.X_val, KMAX), d.Y_val,
                         C.HERE / f"cosmo_cnn_kmax{KMAX:g}.pt", device)

    m, s = C.predict_net(net, C.lowpass(d.X_test, KMAX), device)
    pred, sig = d.denorm(m), s * d.y_span
    rmse = np.sqrt(np.mean((pred - d.truth_test) ** 2, axis=0))
    cover = np.mean(np.abs(pred - d.truth_test) < sig, axis=0)
    print(f"test set: RMSE Om {rmse[0]:.4f}  s8 {rmse[1]:.4f} | truth within 1 sigma {cover[0]:.0%} {cover[1]:.0%}"
          f" | mean predicted sigma Om {sig[:, 0].mean():.4f} s8 {sig[:, 1].mean():.4f}")

    mc, sc = C.predict_net(net, C.lowpass(d.X_cv, KMAX), device)
    pred_cv, sig_cv = d.denorm(mc), sc * d.y_span
    print(f"CV set ({len(pred_cv)} maps at Om = {d.fid[0]}, s8 = {d.fid[1]}): mean prediction "
          f"Om {pred_cv[:, 0].mean():.4f} s8 {pred_cv[:, 1].mean():.4f} | scatter Om {pred_cv[:, 0].std():.4f} "
          f"s8 {pred_cv[:, 1].std():.4f} | mean predicted sigma Om {sig_cv[:, 0].mean():.4f} "
          f"s8 {sig_cv[:, 1].mean():.4f}")
    print("CV simulation 0, map 0: Om {:.3f} +- {:.3f}, s8 {:.3f} +- {:.3f}".format(
        pred_cv[0, 0], sig_cv[0, 0], pred_cv[0, 1], sig_cv[0, 1]))
    np.savez(C.HERE / "cnn_kmax1_predictions.npz", pred_test=pred, sig_test=sig, truth_test=d.truth_test,
             pred_cv=pred_cv, sig_cv=sig_cv)
    print("saved cnn_kmax1_predictions.npz")
