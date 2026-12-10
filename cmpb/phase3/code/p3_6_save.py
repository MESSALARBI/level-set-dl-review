# Phase 3, part 6: a first look, and one zip to download (results, new model, and the code that produced them).
uqd = pd.read_csv(RES_UQ)
cols = [c for c in uqd.columns if c.startswith(('auroc', 'auprc', 'ece', 'err_rate'))]
print('uncertainty metrics, test patients, mean per model:')
print(uqd[uqd.split == 'test'].groupby('model')[cols].mean().round(3).to_string())
r = pd.read_csv(RES_R); t = r[(r.split == 'test') & (r.model == NEW_REF)]
if len(t):
    b = t[t.method == 'cnn'].set_index('patient').dice
    t = t.assign(d=t.dice.values - b.loc[t.patient].values)
    print(f'\n{NEW_REF}: U-Net test Dice {b.mean():.4f}; mean dDice per method:')
    print(t.groupby('method').d.mean().round(4).to_string())
code = [f for f in glob.glob(f'{KAGGLE_IN}/**/*.py', recursive=True) if os.path.basename(f).startswith(('p3_', 'ugls_p2'))]
for f in code + ['ugls.py']: shutil.copy(f, OUT3)
shutil.copy(f'{MODELS_DIR}/{NEW_REF}.pt', OUT3)
shutil.make_archive(f'{BASE}/phase3_results', 'zip', f'{BASE}/phase3', 'results')
print('zip ready:', round(os.path.getsize(f'{BASE}/phase3_results.zip') / 1e6, 1), 'MB')
print('part 6 OK')
