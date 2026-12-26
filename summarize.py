"""Median across fresh processes. Cold-batch experiments are distinct runs."""
from pathlib import Path
import csv
import json
from statistics import median
import sys


def main(root):
    summary = []
    for group,methods in [('run',['gather','tiled','reuse','sparse','native']),
                          ('challenge',['fast','native','hybrid'])]:
        for field in ('A','B'):
            for method in methods:
                def read(suffix):
                    return [json.loads(p.read_text()) for p in sorted(root.glob(
                        f'{group}{suffix}-{field}-{method}-*.json'))]
                single,batch=read(''),read('-batch')
                n=1 if method in ('gather','tiled') else 3
                if len(single)!=n or len(batch)!=3:
                    raise ValueError(f'incomplete run: {group}-{method}-{field}')
                def med(attr,rows=single,factor=1):
                    return round(median([r[attr]*factor for r in rows]),6)
                projection=[row['setup_s']+sum(row['query_s']) for row in single]
                info = dict(series=group,field=field,method=method,n=n,
                          geo_s=med('geometry_s'),io_s=med('local_io_s'),build_s=med('setup_s'),
                          first_s=med('first_total_s'),warm_ms=med('warm_median_s',factor=1000),
                          seq16_s=med('seq16_s'),seq_min=min(r['seq16_s'] for r in single),
                          seq_max=max(r['seq16_s'] for r in single),
                          seq_cpu_s=med('seq16_cpu_s'),compute16_s=round(median(projection),6),
                          seq_peak_MiB=med('seq_peak_bytes',factor=2**-20),
                          cold_batch16_s=med('batch_total_s',batch),
                          warm_batch16_ms=med('warm_batch16_s',factor=1000),
                          batch_peak_MiB=med('peak_bytes',batch,2**-20))
                summary.append(info)
                print(group,field,method,*(round(info[k],4) for k in
                      ['first_s','warm_ms','seq16_s','seq_cpu_s','seq_peak_MiB','compute16_s','cold_batch16_s','warm_batch16_ms']))
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('evidence'))

