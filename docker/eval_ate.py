"""ATE of the Coxgraph per-client trajectories (opt_c<N>.txt) against EuRoC ground truth.

Usage: eval_ate.py <out_dir> <data_dir>   (data_dir holds MH_01_easy_gt.csv, MH_02_easy_gt.csv)
Prints per-client ATE after an own rigid alignment, and the joint ATE with ONE rigid transform
for both clients: it is small only if the server fused both maps into a common frame.
"""
import sys

import numpy as np

SEQS = ((0, 'MH_01_easy'), (1, 'MH_02_easy'))


def load_est(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1:4]


def load_gt(path):
    data = np.loadtxt(path, delimiter=',', comments='#')
    return data[:, 0] * 1e-9, data[:, 1:4]


def associate(t_est, p_est, t_gt, p_gt, max_dt=0.02):
    idx = np.clip(np.searchsorted(t_gt, t_est), 1, len(t_gt) - 1)
    idx = np.where(np.abs(t_gt[idx - 1] - t_est) < np.abs(t_gt[idx] - t_est), idx - 1, idx)
    keep = np.abs(t_gt[idx] - t_est) < max_dt
    return p_est[keep], p_gt[idx[keep]]


def align(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - mu_s).T @ (dst - mu_d))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ d @ u.T
    return rot, mu_d - rot @ mu_s


def rmse(rot, trans, est, gt):
    err = np.linalg.norm(est @ rot.T + trans - gt, axis=1)
    return float(np.sqrt((err ** 2).mean()))


def main(out_dir, data_dir):
    pairs = []
    for cid, seq in SEQS:
        t_e, p_e = load_est('%s/opt_c%d.txt' % (out_dir, cid))
        t_g, p_g = load_gt('%s/%s_gt.csv' % (data_dir, seq))
        est, gt = associate(t_e, p_e, t_g, p_g)
        pairs.append((est, gt))
        print('[ate] client %d (%s): %d poses, own-alignment ATE RMSE %.3f m'
              % (cid, seq, len(est), rmse(*align(est, gt), est, gt)))
    est = np.vstack([p[0] for p in pairs])
    gt = np.vstack([p[1] for p in pairs])
    rot, trans = align(est, gt)
    print('[ate] joint alignment (one transform for both clients): ATE RMSE %.3f m'
          % rmse(rot, trans, est, gt))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
