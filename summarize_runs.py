"""Summarize a field_runs.csv log without counting missing errors as zero."""
import argparse
import csv
from statistics import mean, median


def summarize(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        trials = list(csv.DictReader(f))
    for mode, final_status in (('open', 'open_measured'), ('closed', 'settled')):
        group = [row for row in trials if row['mode'] == mode]
        finished = [row for row in group if row['status'] == final_status]
        errors = [float(row['final_error_mm']) for row in finished if row['final_error_mm']]
        durations = [float(row['t_s']) for row in finished if row['t_s']]
        print(f'{mode}: valid {len(finished)}/{len(group)}; <=2 mm {sum(e <= 2 for e in errors)}/{len(group)}')
        if errors and durations:
            print(f'  mean/maximum error {mean(errors):.3f}/{max(errors):.3f} mm; median elapsed {median(durations):.3f} s')
        for status in sorted({row['status'] for row in group if row['status'] != final_status}):
            print(f'  {status}: {sum(row["status"] == status for row in group)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    summarize(parser.parse_args().csv)
