"""Check archived scores only. Python 3.11+, no downloads or model runs."""
import csv
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
POLICIES = ('Store', 'FIFO', 'Smart', 'Dream', 'Core', 'Credit')
MODES = ('BM25', 'MiniLM', 'Fusion')


def load():
    with ZipFile(ROOT / 'Scores.zip') as archive:
        def read(name):
            return list(csv.DictReader(io.TextIOWrapper(archive.open(name), encoding='utf-8-sig')))
        rows = read('cases.csv')
        flags = read('M599_380_Question_Map.csv')
    assert len(rows) == 48000
    assert len(flags) == 380 and {int(f['index']) for f in flags} == set(range(120,500))
    ids = {int(f['index']) for f in flags if f['evidence_eligible']=='1'
           and f['initial_pilot_5']=='0' and f['earlier_Relay_130']=='0'}
    assert len(ids) == 219
    return rows, ids


def summary(rows, ids):
    result = {}
    for label, group, eligible in [('benchmark',set(range(500)),470),
                                   ('development',set(range(120)),116),
                                   ('remaining',set(range(120,500)),354),
                                   ('retrospective',ids,219)]:
        result[label] = {}
        for mode in MODES:
            for policy in POLICIES:
                sample = [r for r in rows if r['source']=='S' and r['budget']=='50'
                          and r['mode']==mode and r['method']==policy and int(r['index']) in group]
                assert len(sample)==len(group) and {int(r['index']) for r in sample}==group
                valid = [r for r in sample if r['retrieved']!='']
                assert len(valid)==eligible
                assert all((int(r['tokens'])>32256)==(r['overflow']=='True') for r in sample)
                def pct(x):
                    return round(100*x,2)
                result[label][mode+'|'+policy] = dict(
                    histories=len(sample), eligible=eligible,
                    saved=pct(1-sum(int(r['used']) for r in sample)/sum(int(r['original']) for r in sample)),
                    retained=pct(mean(float(r['retained']) for r in valid)),
                    before=pct(mean(float(r['retrieved']) for r in valid)),
                    after=pct(mean(0 if r['overflow']=='True' else float(r['retrieved']) for r in valid)),
                    refused=sum(r['overflow']=='True' for r in valid))
    return result


if __name__ == '__main__':
    data = summary(*load())
    if data != json.loads((ROOT / 'Aggregates.json').read_bytes()):
        raise SystemExit('Mismatch with Aggregates.json')
    print('All 72 S-Cleaned comparisons at half storage verified.')
    for group, table in data.items():
        print(group, '  search|policy   retained   before   after   refused')
        for key, r in table.items():
            print(f"{key:16} {r['retained']:8.2f} {r['before']:8.2f} {r['after']:8.2f} {r['refused']:5}")
