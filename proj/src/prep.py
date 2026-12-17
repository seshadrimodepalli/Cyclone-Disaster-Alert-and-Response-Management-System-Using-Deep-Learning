# Cleaned data -> direct multi-horizon deep-learning models -> honest accuracy per forecast interval -> data/data.json
# Run:  python prep.py   (then prep_tracks.py, build.py)
import json, os, pickle, math
import numpy as np, pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from dataset import load_D, build, km, FEATS, HORIZONS

tf.keras.utils.set_random_seed(42)

D = load_D()
print(len(D), 'model rows', D.sid.nunique(), 'systems', D.year.min(), D.year.max())
X, Y, M = build(D)
TARGETS = ['dlat', 'dlon', 'dwind_kt', 'dcentral_pressure_hpa', 'ddP_hpa']
LAM = 3.0


def fit_ridge(Xa, Ya, lam=LAM):
    mu = Xa.mean(0); sd = Xa.std(0) + 1e-9
    Z = np.c_[np.ones(len(Z := (Xa - mu) / sd)), Z]
    R = lam * np.eye(Z.shape[1]); R[0, 0] = 0
    return mu, sd, np.linalg.solve(Z.T @ Z + R, Z.T @ Ya)

def fit(Xa, Ya, epochs=20):
    mu = Xa.mean(0).astype('float32')
    sd = (Xa.std(0) + 1e-9).astype('float32')
    ymu = Ya.mean(0).astype('float32')
    ysd = (Ya.std(0) + 1e-9).astype('float32')
    Z = ((Xa - mu) / sd).astype('float32')
    Zy = ((Ya - ymu) / ysd).astype('float32')
    net = Sequential([
        tf.keras.layers.Input(shape=(Z.shape[1],)),
        Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        Dense(32, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        Dense(Ya.shape[1])
    ])
    net.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss='huber')
    net.fit(Z, Zy, epochs=epochs, batch_size=64, shuffle=True, verbose=0)
    weights = []
    for kernel, bias in zip(net.weights[0::2], net.weights[1::2]):
        weights.append({'kernel': kernel.numpy().round(6).tolist(), 'bias': bias.numpy().round(6).tolist()})
    return {'kind': 'dnn', 'mu': mu.round(4).tolist(), 'sd': sd.round(4).tolist(),
            'ymu': ymu.round(6).tolist(), 'ysd': ysd.round(6).tolist(), 'weights': weights}


def apply(Xe, model):
    if model['kind'] == 'ridge':
        mu, sd, W = model['mu'], model['sd'], np.array(model['W'])
        return np.c_[np.ones(len(Xe)), (Xe - mu) / sd] @ W
    mu = np.array(model['mu']); sd = np.array(model['sd'])
    ymu = np.array(model['ymu']); ysd = np.array(model['ysd'])
    z = ((Xe - mu) / sd).astype('float32')
    for i, layer in enumerate(model['weights']):
        z = z @ np.array(layer['kernel']) + np.array(layer['bias'])
        if i < len(model['weights']) - 1:
            z = np.maximum(z, 0)
    return z * ysd + ymu


def bearing(dlat, dlon, lat):
    return (np.degrees(np.arctan2(dlon * np.cos(np.radians(lat)), dlat)) + 360) % 360


years = [int(y) for y in sorted(M.year.unique())]
rows, model, loyo, preds_out = [], {}, {y: {} for y in years}, []
os.makedirs('../data', exist_ok=True); os.makedirs('../model', exist_ok=True); os.makedirs('../results', exist_ok=True)
for H in HORIZONS:
    m = (M.H == H).values
    Xh, Yh, yr = X[m], Y[m], M.year.values[m]
    P = np.zeros_like(Yh)           # leave-one-year-out predictions (each year predicted by a model that never saw it)
    for y in years:
        te = yr == y
        if te.sum() == 0:
            continue
        dnn = fit(Xh[~te], Yh[~te])
        P[te] = apply(Xh[te], dnn)
        loyo[y][H] = dnn
    # 2024-2026 hold-out: model trained on <2024 only
    tr = yr < 2024
    Ph = np.zeros_like(Yh)
    if (~tr).sum():
        holdout_dnn = fit(Xh[tr], Yh[tr]); Ph[~tr] = apply(Xh[~tr], holdout_dnn)
    err = km(0, 0, P[:, 0] - Yh[:, 0], P[:, 1] - Yh[:, 1])
    errh = km(0, 0, Ph[:, 0] - Yh[:, 0], Ph[:, 1] - Yh[:, 1])
    stay = km(0, 0, Yh[:, 0], Yh[:, 1])
    sl = km(0, 0, Xh[:, 6] * H / 6 - Yh[:, 0], Xh[:, 7] * H / 6 - Yh[:, 1])      # straight-line continuation of the last 6 h motion
    hp = Xh[:, 8] == 1
    moved = np.hypot(Yh[:, 0], Yh[:, 1] * np.cos(np.radians(Xh[:, 0]))) * 111.19 > 20
    bdiff = np.abs((bearing(P[:, 0], P[:, 1], Xh[:, 0]) - bearing(Yh[:, 0], Yh[:, 1], Xh[:, 0]) + 180) % 360 - 180)
    ho = (~tr) & hp
    rows.append({
        'lead_h': H, 'samples_all': int(len(Xh)), 'samples_with_previous_position': int(hp.sum()),
        'mean_track_error_km': round(float(err[hp].mean()), 1), 'median_km': round(float(np.median(err[hp])), 1),
        'p70_km': round(float(np.percentile(err[hp], 70)), 1), 'p90_km': round(float(np.percentile(err[hp], 90)), 1),
        'pct_within_25km': round(float((err[hp] <= 25).mean() * 100), 1), 'pct_within_50km': round(float((err[hp] <= 50).mean() * 100), 1),
        'mean_track_error_km_all_samples': round(float(err.mean()), 1),
        'straight_line_km': round(float(sl[hp].mean()), 1), 'stays_in_place_km': round(float(stay[hp].mean()), 1),
        'holdout_2024_26_model_km': round(float(errh[ho].mean()), 1) if ho.sum() else None,
        'holdout_2024_26_straight_line_km': round(float(sl[ho].mean()), 1) if ho.sum() else None,
        'holdout_samples': int(ho.sum()),
        'wind_MAE_kmh': round(float(np.abs(P[:, 2] - Yh[:, 2]).mean() * 1.852), 1),
        'central_pressure_MAE_hpa': round(float(np.abs(P[:, 3] - Yh[:, 3]).mean()), 1),
        'pressure_drop_MAE_hpa': round(float(np.abs(P[:, 4] - Yh[:, 4]).mean()), 1),
        'movement_direction_MAE_deg': round(float(bdiff[hp & moved].mean()), 1),
    })
    dnn = fit(Xh, Yh)         # deployed model: all years
    model[H] = {**dnn, 'n': int(len(Xh))}
    pd.concat([pd.DataFrame(Xh, columns=FEATS), pd.DataFrame(Yh, columns=['target_' + t for t in TARGETS]),
               pd.Series(yr, name='year'), pd.Series(np.where(tr, 'train(<2024)', 'test(2024-26)'), name='split')], axis=1
              ).to_csv('../data/training_samples_%dh.csv' % H, index=False)
    pd.DataFrame({
        'target': ['target_' + t for t in TARGETS],
        'model': ['dense-neural-network'] * len(TARGETS),
        'architecture': ['14-64-32-5'] * len(TARGETS),
        'training_samples': [int(len(Xh))] * len(TARGETS)
    }).to_csv('../model/ridge_weights_%dh.csv' % H, index=False)
    preds_out.append(pd.DataFrame({'lead_h': H, 'year': yr, 'system_id': M.sid2.values[m], 'lat': Xh[:, 0], 'lon': Xh[:, 1], 'has_previous_position': hp.astype(int),
                                   'error_km': err.round(1), 'straight_line_error_km': np.where(hp, sl, np.nan).round(1)}))
A = pd.DataFrame(rows)
A.to_csv('../results/accuracy_by_interval.csv', index=False)
pd.concat(preds_out).to_csv('../results/loyo_track_errors.csv', index=False)
print(A[['lead_h', 'samples_with_previous_position', 'mean_track_error_km', 'median_km', 'pct_within_50km', 'straight_line_km', 'stays_in_place_km',
         'holdout_2024_26_model_km', 'wind_MAE_kmh', 'central_pressure_MAE_hpa', 'pressure_drop_MAE_hpa', 'movement_direction_MAE_deg']].to_string(index=False))
pickle.dump({'features': FEATS, 'targets': TARGETS, 'models': model}, open('../model/trained_models.pkl', 'wb'))

# ---- cleaned data export + data.json for the page ----
C = D[['sid', 'year', 'name', 'basin', 't', 'lat', 'lon', 'wind', 'dp', 'p']].copy()
C.columns = ['system_id', 'year', 'name', 'basin', 'datetime_utc', 'lat', 'lon', 'max_wind_kt', 'pressure_drop_hpa', 'pressure_hpa']
C['wind_kmh'] = (C.max_wind_kt * 1.852).round(1); C['name'] = C['name'].replace('', 'UNNAMED').fillna('UNNAMED')
C.to_csv('../data/cleaned_best_tracks.csv', index=False)
sids = list(D.sid.unique()); sm = {s: i for i, s in enumerate(sids)}
names = []
for s in sids:
    g = D[D.sid == s].iloc[0]; n = str(g['name']).strip(); n = '' if n in ('nan', '-', '--') else n
    names.append([s, g.basin if isinstance(g.basin, str) else '', n])
pts = [[round(r.lat, 2), round(r.lon, 2), int(r.wind), round(r.dp, 1), round(r.p), int(r.h), sm[r.sid], r.pe, r.de] for r in D.itertuples()]
acc = {int(r['lead_h']): r for r in rows}
json.dump({'model': model, 'loyo': loyo, 'acc': acc, 'feats': FEATS, 'sys': names, 'pts': pts}, open('../data/data.json', 'w'), separators=(',', ':'))
print('data.json', os.path.getsize('../data/data.json'), 'bytes')
