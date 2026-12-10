# Phase 2, part 6: a first look, and one zip to download (results + the code that produced them).
t2s = res2[res2.split == 'test'].copy()
base2 = t2s[t2s.variant == 'cnn'].set_index(['patient', 'model']).dice
t2s['d_dice'] = t2s.dice.values - base2.loc[list(zip(t2s.patient, t2s.model))].values
s = t2s.groupby(['model', 'variant'])[['err_in_gate', 'fixed', 'broken', 'gate_vox']].sum()
look = t2s.groupby(['model', 'variant']).d_dice.mean().unstack(0).round(4)
look.loc[:, 'fixed % (all models)'] = (100 * s.fixed.groupby('variant').sum() / s.err_in_gate.groupby('variant').sum().clip(lower=1)).round(1)
print(look.to_string())
code = [f for f in glob.glob(f'{KAGGLE_IN}/**/*.py', recursive=True) if os.path.basename(f).startswith(('p2_', 'ugls_p2'))]
for f in code + ['ugls.py']: shutil.copy(f, OUT2)
shutil.make_archive(f'{BASE}/phase2_results', 'zip', f'{BASE}/phase2', 'results')
print('zip ready:', round(os.path.getsize(f'{BASE}/phase2_results.zip') / 1e6, 1), 'MB')
print('part 6 OK')
