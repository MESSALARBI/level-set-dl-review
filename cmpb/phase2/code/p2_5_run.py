# Phase 2, part 5: every validation and test patient, five U-Nets, 13 variants. Saved after every patient.
RES2 = f'{OUT2}/results_phase2.csv'
rows2 = pd.read_csv(RES2).to_dict('records') if os.path.exists(RES2) else []
done2 = {(r['patient'], r['model']) for r in rows2}
ORDER = [('val', p) for p in P1['val']] + [('test', p) for p in P1['test']]
t_start = time.time()
for j, (split_name, pid) in enumerate(ORDER):
    todo = [n for n in MODELS if (pid, n) not in done2]
    if not todo: continue
    t0 = time.time()
    infer_patient2(pid)
    img, t2, gt, outputs = load_patient2(pid)
    for name in todo:
        pm, pv = outputs(name)
        rows2 += [dict(r, split=split_name) for r in evaluate2(pid, img, t2, gt, pm, pv, name)]
    pd.DataFrame(rows2).to_csv(RES2 + '.tmp', index=False); os.replace(RES2 + '.tmp', RES2)
    print(f'{split_name} {pid} ({j + 1}/{len(ORDER)}): {len(todo)} models in {time.time() - t0:.0f}s')
res2 = pd.read_csv(RES2)
n2 = res2.groupby('split').patient.nunique().to_dict()
print(f'finished ({(time.time() - t_start) / 60:.1f} min this session); patients:', n2, f"(expected val {len(P1['val'])}, test {len(P1['test'])})")
print('voxels changed outside the gate (must be 0):', int(res2.changed_outside_gate.sum()))
print('part 5 OK')
