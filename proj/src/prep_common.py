# Shared, auditable loader for the IMD best-track workbook.
# Every row that has a numeric latitude AND longitude is kept (7,451 rows) with its Excel sheet + row number.
# Repairs are applied only when unambiguous and are recorded per row in the `fix` column; rows whose timestamp
# cannot be validated are flagged (`tflag`) so training / prediction can exclude them while the Historical tab still shows them.
import datetime as dt
import re
import numpy as np
import pandas as pd

XLSX = '../data/best_tracks_1982-2026.xlsx'
COLS = ['ser', 'basin', 'name', 'date', 'time', 'lat', 'lon', 'ci', 'ecp', 'wind', 'dp', 'grade']
BLANK_NAMES = {'', '-', '--', 'NAN', 'NONE', 'NULL'}
AMBIENT = 1004.0          # median(ECP + delta-P) in this workbook


def parse_hhmm(v):
    """Return minutes after 00:00 (0..1440) or None."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
        return None
    if isinstance(v, (dt.time, dt.datetime, pd.Timestamp)):
        return v.hour * 60 + v.minute
    s = str(v).strip()
    m = re.fullmatch(r'(\d{1,2}):(\d{2})(?::\d{2})?', s)
    if m:
        return int(m[1]) * 60 + int(m[2])
    d = re.sub(r'\D', '', s.split('.')[0])
    if not d:
        return None
    n = int(d)
    if len(d) <= 2:          # "3" or "03" = hours
        n *= 100
    hh, mm = divmod(n, 100)
    if mm > 59 or hh > 24 or (hh == 24 and mm):
        return None
    return hh * 60 + mm


def parse_date(v):
    """Return Timestamp (date only) or None (blank cell = carry the previous date)."""
    if v is None or v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (dt.datetime, pd.Timestamp)):
        return pd.Timestamp(v).normalize()
    if isinstance(v, dt.date):
        return pd.Timestamp(v)
    s = str(v).strip()
    for fmt in ('%d-%m-%Y', '%d/%m/%Y', '%d.%m.%Y', '%Y-%m-%d', '%d-%m-%y', '%d/%m/%y'):
        try:
            return pd.Timestamp(dt.datetime.strptime(s, fmt))
        except ValueError:
            pass
    p = pd.to_datetime(s, dayfirst=True, errors='coerce')
    return None if pd.isna(p) else p.normalize()


def _clean_name(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ''
    s = re.sub(r'\s+', ' ', str(v)).strip().upper()
    return '' if s in BLANK_NAMES or not re.search(r'[A-Z]{2}', s) else s


def _safe_ts(y, m, d):
    try:
        return pd.Timestamp(year=int(y), month=int(m), day=int(d))
    except (ValueError, TypeError):
        return None


def load_all(xlsx=XLSX):
    x = pd.ExcelFile(xlsx)
    out = []
    for sheet in x.sheet_names:
        y = int(sheet)
        d = x.parse(sheet, header=None).iloc[:, :12].copy()
        d.columns = COLS
        d['xl_row'] = d.index + 1
        for c in ('lat', 'lon', 'wind', 'ecp', 'dp'):
            d[c] = pd.to_numeric(d[c], errors='coerce')
        d = d[d.lat.notna() & d.lon.notna()].copy()
        d['ser_f'] = pd.to_numeric(d.ser, errors='coerce').ffill()
        d = d[d.ser_f.notna()].copy()
        run = (d.ser_f != d.ser_f.shift()).cumsum()
        d['run'] = run
        # re-used serial numbers become separate systems: 1992-3, 1992-3b, ...
        sid_of, seen = {}, {}
        for r, s in d.groupby('run', sort=False).ser_f.first().items():
            k = int(s)
            n = seen.get(k, 0)
            seen[k] = n + 1
            sid_of[r] = f'{y}-{k}' + ('' if n == 0 else chr(ord('a') + n))
        d['sid'] = d.run.map(sid_of)
        recs = []
        for sid, g in d.groupby('sid', sort=False):
            name = next((n for n in (_clean_name(v) for v in g.name) if n), '')
            basin = next((str(b).strip().upper() for b in g.basin if isinstance(b, str) and b.strip() and b.strip() != '-'), '')
            prev_t, prev_date, prev_min = None, None, 0
            for r in g.itertuples():
                notes = []
                dd, tm = parse_date(r.date), parse_hhmm(r.time)
                if tm is None:
                    tm = prev_min
                    notes.append('time unreadable: previous time used')
                carried = dd is None
                if carried:
                    dd = prev_date
                if dd is None:       # first row of a system without a date
                    dd = pd.Timestamp(year=y, month=1, day=1)
                    notes.append('date missing')
                t = dd + pd.Timedelta(minutes=tm)
                if prev_t is None:
                    if t.year not in (y, y + 1):
                        t2 = _safe_ts(y, dd.month, dd.day)
                        if t2 is not None:
                            notes.append(f'year {t.year} -> {y}')
                            t = t2 + pd.Timedelta(minutes=tm)
                else:
                    gap = (t - prev_t) / pd.Timedelta(hours=1)
                    if carried and gap < -1:                         # blank date + clock went back = next day
                        t += pd.Timedelta(days=1)
                        gap += 24
                        notes.append('day rollover')
                    if not (0 < gap <= 36):
                        cands = []
                        if not carried:
                            if dd.day <= 12:
                                cands.append(('day/month swapped', _safe_ts(dd.year, dd.day, dd.month)))
                            for yy in {y, prev_t.year, prev_t.year + 1}:
                                cands.append((f'year {dd.year} -> {yy}', _safe_ts(yy, dd.month, dd.day)))
                            if dd.day <= 12:
                                for yy in {y, prev_t.year, prev_t.year + 1}:
                                    cands.append((f'day/month swapped, year -> {yy}', _safe_ts(yy, dd.day, dd.month)))
                        for lab, c in cands:
                            if c is None:
                                continue
                            tt = c + pd.Timedelta(minutes=tm)
                            g2 = (tt - prev_t) / pd.Timedelta(hours=1)
                            if 0 < g2 <= 36:
                                t, gap = tt, g2
                                notes.append('date repaired: ' + lab)
                                break
                    if not (0 < gap <= 36):
                        notes.append(f'timestamp uncertain (gap {gap:.0f} h)')
                prev_t, prev_date, prev_min = t, t.normalize(), tm
                recs.append((r.Index, sid, y, r.xl_row, basin, name, t, r.lat, r.lon, r.ci, r.ecp, r.wind, r.dp, r.grade, '; '.join(notes)))
        out.append(pd.DataFrame(recs, columns=['_i', 'sid', 'sheet', 'xl_row', 'basin', 'name', 't', 'lat', 'lon', 'ci', 'ecp', 'wind', 'dp', 'grade', 'fix']))
    A = pd.concat(out, ignore_index=True).drop(columns='_i')
    A['tflag'] = A.fix.str.contains('uncertain|unreadable|date missing')
    A['h'] = ((A.t - pd.Timestamp('1970-01-01')) / pd.Timedelta(hours=1)).round().astype(int)
    # position jumps (> 100 km/h between consecutive fixes with a valid time step)
    la, lo, hh = A.lat.values, A.lon.values, A.h.values
    same = (A.sid.values[1:] == A.sid.values[:-1])
    dist = 111.19 * np.hypot(la[1:] - la[:-1], (lo[1:] - lo[:-1]) * np.cos(np.radians((la[1:] + la[:-1]) / 2)))
    dh = hh[1:] - hh[:-1]
    jump = np.zeros(len(A), bool)
    jump[1:] = same & (dh > 0) & (dist / np.maximum(dh, 1) > 100)
    A['jump'] = jump
    A['region_ok'] = A.lat.between(0, 40) & A.lon.between(40, 110)
    return A
