"""Read-only audit of the existing v4 SQLite dataset. Python standard library only."""
import argparse
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

TABLES = ('structural_features', 'maia2_features', 'maia2_ply3_features', 'maia2_v4_features')
EXPECTED = {'train': 3858440, 'val': 482400, 'test': 482428}

def normalize_fen(fen):
    parts = fen.split() if fen else []
    return ' '.join(parts[:4]) if len(parts) == 6 else None

def rows(conn, sql):
    return [dict(r) for r in conn.execute(sql)]

def audit(db):
    conn = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    conn.create_function('norm_fen', 1, normalize_fen, deterministic=True)
    conn.execute('PRAGMA query_only=ON')
    conn.execute('PRAGMA temp_store=FILE')
    conn.execute('BEGIN')
    try:
        report = {'database': str(db.resolve()), 'utc': datetime.now(timezone.utc).isoformat(), 'expected_counts': EXPECTED}
        print('1/4 Raw split counts and RD checks...', flush=True)
        report['raw'] = rows(conn, '''SELECT split, COUNT(*) AS n, AVG(rating) AS mean_rating,
            MIN(rating_deviation) AS min_rd, MAX(rating_deviation) AS max_rd,
            SUM(CASE WHEN rating_deviation IS NULL OR rating_deviation <= 0 OR rating_deviation > 90 THEN 1 ELSE 0 END) AS bad_rd,
            SUM(CASE WHEN norm_fen(fen) IS NULL THEN 1 ELSE 0 END) AS malformed_fen
            FROM raw_puzzles GROUP BY split''')
        report['counts_match'] = {r['split']:r['n'] for r in report['raw']} == EXPECTED
        print('2/4 Cross-split normalized raw FEN overlap (disk sorting)...', flush=True)
        report['fen_overlap'] = rows(conn, '''WITH g AS (
            SELECT norm_fen(fen) AS f,
            SUM(CASE WHEN split='train' THEN 1 ELSE 0 END) AS tr,
            SUM(CASE WHEN split='val' THEN 1 ELSE 0 END) AS va,
            SUM(CASE WHEN split='test' THEN 1 ELSE 0 END) AS te
            FROM raw_puzzles WHERE norm_fen(fen) IS NOT NULL GROUP BY f
        ) SELECT COUNT(*) AS distinct_fens,
            COALESCE(SUM(tr>0 AND va>0),0) AS train_val_groups,
            COALESCE(SUM(tr>0 AND te>0),0) AS train_test_groups,
            COALESCE(SUM(va>0 AND te>0),0) AS val_test_groups,
            COALESCE(SUM(CASE WHEN va>0 OR te>0 THEN tr ELSE 0 END),0) AS affected_train_rows,
            COALESCE(SUM(CASE WHEN tr>0 OR te>0 THEN va ELSE 0 END),0) AS affected_val_rows,
            COALESCE(SUM(CASE WHEN tr>0 OR va>0 THEN te ELSE 0 END),0) AS affected_test_rows,
            COALESCE(SUM(CASE WHEN tr>0 THEN te ELSE 0 END),0) AS test_rows_seen_in_train
            FROM g''')[0]
        print('3/4 Feature table coverage and actual v4 join counts...', flush=True)
        existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        report['features'] = {}
        for t in TABLES:
            if t not in existing:
                report['features'][t] = {'missing_table': True}; continue
            report['features'][t] = {'coverage': rows(conn, f'''SELECT r.split, COUNT(*) AS raw_n,
                SUM(CASE WHEN f.puzzle_id IS NULL THEN 1 ELSE 0 END) AS missing_rows
                FROM raw_puzzles r LEFT JOIN {t} f ON r.puzzle_id=f.puzzle_id GROUP BY r.split'''),
                'orphan_rows': conn.execute(f'SELECT COUNT(*) FROM {t} f LEFT JOIN raw_puzzles r ON f.puzzle_id=r.puzzle_id WHERE r.puzzle_id IS NULL').fetchone()[0],
                'duplicate_ids': conn.execute(f'SELECT COUNT(*)-COUNT(DISTINCT puzzle_id) FROM {t}').fetchone()[0]}
        if set(TABLES)<=existing:
            joins = ' '.join(f'INNER JOIN {t} f{i} ON r.puzzle_id=f{i}.puzzle_id' for i,t in enumerate(TABLES))
            report['v4_join'] = rows(conn, f'SELECT r.split, COUNT(*) AS n FROM raw_puzzles r {joins} GROUP BY r.split')
        else: report['v4_join'] = None
        print('4/4 Numeric feature validity checks...', flush=True)
        for t in TABLES:
            if t not in existing: continue
            cols = [r['name'] for r in conn.execute(f'PRAGMA table_info({t})') if r['name']!='puzzle_id']
            exprs = []
            for i,c in enumerate(cols):
                q='"'+c.replace('"','""')+'"'
                exprs.append(f'SUM(CASE WHEN {q} IS NULL OR typeof({q}) NOT IN (\'real\',\'integer\') OR abs({q}) > 1.7976931348623157e308 THEN 1 ELSE 0 END) AS c{i}')
            result = conn.execute(f'SELECT {", ".join(exprs)} FROM {t}').fetchone() if exprs else []
            report['features'][t]['invalid_numeric_cells'] = {c:int(result[i] or 0) for i,c in enumerate(cols) if result[i]}
        report['limitations'] = ['FEN normalization drops only halfmove and fullmove counters; this checks raw FEN, not solver position after Moves[0], transpositions or near-duplicates.', 'Finite default feature vectors cannot be distinguished from successful inference without extraction logs or flags.', 'No model evaluation or training is performed.']
        return report
    finally: conn.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path(__file__).resolve().parent.parent/'data'/'puzzles.db')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent.parent/'reports'/'dataset_audit.json')
    a=p.parse_args()
    if not a.db.is_file(): p.error(f'Database not found: {a.db}')
    if a.out.resolve()==a.db.resolve() or a.out.exists(): p.error('Output already exists or points to database; choose a new --out path.')
    report=audit(a.db)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    print(f'Saved: {a.out}')

if __name__=='__main__': main()
