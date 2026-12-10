# Phase 3, part 2: the split of phase 1, rebuilt and checked (identical to phase-1 cell 6), and the patients unpacked.
P1_F = f'{ROOT}/phase1_split.json'
if STAGE == 'refine':      # CPU session: the split was fixed by the first session
    P1 = json.load(open(P1_F)); CS = P1['case_study']
    print(f"split loaded: test {len(P1['test'])}, val {len(P1['val'])}")
else:
    def pid_of(p): return os.path.basename(p.rstrip('/'))
    if os.path.exists(ALL_F) and TAR:      # Kaggle tar: the draw uses the full sorted list, exactly as on Colab
        cases = sorted(f'{DATA_DIR}/{p}/' for p in json.load(open(ALL_F)))
    else:
        cases = sorted(glob.glob(f'{DATA_DIR}/BraTS2021_*/'))
    ALL = [pid_of(c) for c in cases]
    print('patients on disk:', len(ALL))

    rng = np.random.default_rng(SEED_CASE); cs = list(cases); rng.shuffle(cs); cs = [pid_of(c) for c in cs[:N_CS]]
    n_tr, n_va = int(SPLIT[0] * len(cs)), int(SPLIT[1] * len(cs))
    CS = {'train': cs[:n_tr], 'val': cs[n_tr:n_tr + n_va], 'test': cs[n_tr + n_va:]}
    if not SMOKE:
        try:
            ref = json.load(urllib.request.urlopen(
                'https://raw.githubusercontent.com/MESSALARBI/level-set-dl-review/main/results/split.json', timeout=30))
            ref = {k: [pid_of(p) for p in v] for k, v in ref.items()}
            assert all(ref[k] == CS[k] for k in CS), 'rebuilt case-study split differs from results/split.json: STOP'
            print('case-study split rebuilt and identical to results/split.json')
        except AssertionError: raise
        except Exception as e: print('WARNING: could not download results/split.json to check the split:', e)

    EXP_F = f'{BASE}/exploratory_ids.txt'
    if SMOKE and not os.path.exists(EXP_F): open(EXP_F, 'w').close()
    if os.path.exists(EXP_F):
        EXP = {l.strip() for l in open(EXP_F) if l.strip()}
        unknown = EXP - set(ALL); assert not unknown, f'IDs not found on disk: {sorted(unknown)[:5]}'
        if not SMOKE and len(EXP) != 120: print(f'WARNING: {len(EXP)} exploratory IDs (expected 120)')
        if EXP & set(cs): print(f'note: {len(EXP & set(cs))} exploratory IDs are also case-study patients')
    elif ALLOW_MISSING_EXPLORATORY:
        EXP = set(); print('WARNING: exploratory IDs not excluded; say so in the paper')
    else:
        raise FileNotFoundError(f'Put the 120 exploratory patient IDs in {EXP_F} (one per line) and run again.')

    pool = sorted(set(ALL) - set(cs) - EXP)
    test = sorted(np.random.default_rng(SEED_NEW).choice(pool, N_TEST, replace=False).tolist())
    def subset(N, seed):
        perm = np.random.default_rng([SEED_NEW, seed]).permutation(len(CS['train']))
        return [CS['train'][i] for i in perm[:N]]                     # nested: N=5 is inside N=10 is inside N=25 ...
    P1 = {'case_study': CS, 'exploratory_excluded': sorted(EXP), 'pool_size': len(pool), 'test': test,
          'val': CS['val'][:N_VAL], 'train_subsets': {f'N{N}_s{s}': subset(N, s) for N in N_SIZES for s in SEEDS}}
    P1['train_subsets'].update({f'N{N}_s0': subset(N, 0) for N in N_EXTRA})
    if os.path.exists(P1_F) and not SMOKE:
        old = json.load(open(P1_F))
        assert old['test'] == P1['test'] and old['train_subsets'] == P1['train_subsets'], 'split changed since the first run: STOP'
    json.dump(P1, open(P1_F, 'w'), indent=1)
    assert not set(test) & (set(cs) | EXP)
    print(f"pool {len(pool)} unused patients -> test {len(test)}, val {len(P1['val'])}")

    NEEDED = set(test) | set(P1['val']) | {p for v in P1['train_subsets'].values() for p in v}
    if TAR:   # Kaggle: unpack only the patients this phase uses (+ the 210 if the reference model must be retrained)
        NEEDED |= set(CS['train'])          # phase 3 retrains N = 210 with 4000 steps
        missing = {p for p in NEEDED if not os.path.exists(f'{DATA_DIR}/{p}/{p}_seg.nii.gz')}
        if missing:
            t0 = time.time()
            with tarfile.open(TAR) as t:
                sel = [m for m in t.getmembers() if m.isfile() and m.name.split('/')[-2] in missing]
                for m in sel: m.name = '/'.join(m.name.split('/')[-2:])
                os.makedirs(DATA_DIR, exist_ok=True); t.extractall(DATA_DIR, members=sel)
            print(f'unpacked {len(missing)} patients in {time.time() - t0:.0f}s')
    assert all(os.path.exists(f'{DATA_DIR}/{p}/{p}_seg.nii.gz') for p in NEEDED), 'some patients are missing on disk'
NEEDED_ALL = set(P1['test']) | set(P1['val']) | set(CS['train'])
assert all(os.path.exists(f'{DATA_DIR}/{p}/{p}_seg.nii.gz') for p in NEEDED_ALL), 'some patients are missing on disk'
print('part 2 OK')
