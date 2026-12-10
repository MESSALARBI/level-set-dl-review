# Phase 3, part 5: for every validation and test patient,
#   (a) seeded MC-dropout outputs of the twelve U-Nets and their uncertainty metrics (all 75 patients);
#   (b) the 16 phase-1 methods for the eleven phase-1 U-Nets, again, on the 32 patients first run without seeds;
#   (c) the 16 phase-1 methods and the 13 phase-2 variants for the new N = 210 model (4000 steps), on all 75 patients.
# Saved after every patient: if the session stops, run parts 1-4 again, then this part; finished patients are skipped.
RES_R = f'{OUT3}/results_phase1_rerun.csv'
RES_P2 = f'{OUT3}/results_phase3_p2.csv'
RES_UQ = f'{OUT3}/uq_metrics.csv'
rd = lambda f: pd.read_csv(f).to_dict('records') if os.path.exists(f) else []
rows_r, rows_p2, rows_uq = rd(RES_R), rd(RES_P2), rd(RES_UQ)
done_r = {(r['patient'], r['model']) for r in rows_r}
done_p2 = {(r['patient'], r['model']) for r in rows_p2}
done_uq = {r['patient'] for r in rows_uq}
RERUN = set(P1['val']) | set(P1['test'][:N_RERUN_TEST])
ORDER = [('val', p) for p in P1['val']] + [('test', p) for p in P1['test']]
K_OF = {s['name']: k for k, s in enumerate(SPECS)}
def save(rows, f): pd.DataFrame(rows).to_csv(f + '.tmp', index=False); os.replace(f + '.tmp', f)

t_start = time.time()
for j, (split_name, pid) in enumerate(ORDER):
    todo_r = [s for s in SPECS if (pid, s['name']) not in done_r and (s['name'] == NEW_REF or pid in RERUN)]
    todo_p2 = (pid, NEW_REF) not in done_p2
    if pid in done_uq and not todo_r and not todo_p2: continue
    t0 = time.time()
    if pid not in done_uq and os.path.exists(f'{INFER_DIR3}/{pid}.npz'): os.remove(f'{INFER_DIR3}/{pid}.npz')   # metrics lost: infer again
    uq = infer_all(pid)                                   # None if this session already has the outputs
    if uq is not None and pid not in done_uq:
        rows_uq += [dict(r, split=split_name) for r in uq]; done_uq.add(pid); save(rows_uq, RES_UQ)
    t1 = time.time()
    img, t2, gt, outputs = load_all(pid)
    for s in todo_r:
        pm, pv, vmax = outputs(s['name'])
        rows_r += [dict(r, split=split_name) for r in evaluate(pid, img, gt, pm, pv, vmax, s, K_OF[s['name']])]
        done_r.add((pid, s['name'])); save(rows_r, RES_R)
    if todo_p2:
        pm, pv, _ = outputs(NEW_REF)
        rows_p2 += [dict(r, split=split_name) for r in evaluate2(pid, img, t2, gt, pm, pv, NEW_REF)]
        done_p2.add((pid, NEW_REF)); save(rows_p2, RES_P2)
    print(f'{split_name} {pid} ({j + 1}/{len(ORDER)}): inference {t1 - t0:.0f}s, refinement of {len(todo_r)} models '
          f'{time.time() - t1:.0f}s | total {(time.time() - t_start) / 60:.0f} min')
r = pd.read_csv(RES_R)
print(f'finished ({(time.time() - t_start) / 60:.1f} min this session)')
print('patients with uncertainty metrics:', len(done_uq), f'(expected {len(ORDER)})')
print('phase-1 re-run, patients per model:', r.groupby('model').patient.nunique().to_dict())
print('voxels changed outside the gate (must be 0):', int(r.changed_outside_gate.sum()) + int(pd.read_csv(RES_P2).changed_outside_gate.sum()))
print('part 5 OK')
