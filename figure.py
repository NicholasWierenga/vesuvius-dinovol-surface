"""Rebuild the private four-map scientific figure from the two exported ZIP files."""
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR",str(Path("scratch/mpl").resolve()))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
import numpy as np
from check_examples import read_example
from fields import FIELDS

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#142c39'})
palette=LinearSegmentedColormap.from_list('signed',[(0,'#17446e'),(.15,'#73aac4'),(2/7,'#f5f2e8'),
    (.48,'#f9c66f'),(.68,'#dd6c36'),(.85,'#9e343e'),(1,'#551936')])
palette.set_bad('#cbd2d5')
fig=plt.figure(figsize=(11.4,10.4),facecolor='white')
fig.text(.065,.948,'Surface similarity from two clicks',size=22,weight='bold')
fig.text(.066,.915,'PHerc. 841   /   w00    •    480-dimensional DINOVOL features    •    Zero normal offset',size=11)
fig.text(.065,.882,'Each row uses one prototype. A ring marks its location. Gray pixels have no data.',size=10)
for j,(l,key,title) in enumerate([(.07,'A','A    Interior   ·   1,024 × 1,024'),(.43,'B','B    Boundary   ·   512 × 512')]):
    fig.text(l,.838,title,weight='bold',size=12)
    u,v,n=FIELDS[key]
    fig.text(l,.819,f'UV origin ({u:,}, {v:,})',color='#516876',size=9)
    for i,(file,source,bottom) in enumerate([('841-A-768-2816.zip','A',.462),('841-B-512-1408.zip','B',.095)]):
        meta,maps=read_example(Path('examples')/file)
        ax=fig.add_axes([l,bottom,.314,.344])
        im=ax.imshow(maps[key],interpolation='nearest',norm=Normalize(-.4,1),cmap=palette)
        if source==key:
            for c,r in [('#fbfbfb',2.8),('#112735',1.35)]:
                ax.plot(n//2,n//2,'o',mfc='none',mec=c,mew=r,ms=12)
        ax.set_axis_off()
        if j==1:
            y=bottom+.092
            fig.text(.784,y,f'Click in {source}',size=13,weight='bold')
            fig.text(.784,y-.023,'UV  '+', '.join(str(x) for x in meta['uv']),size=10)
            fig.text(.784,y-.049,'Ring marks the prototype',color='#526b77',size=8.5)
fig.text(.784,.804,'Cosine similarity',size=10,weight='bold')
cb=fig.colorbar(im,cax=fig.add_axes([.784,.769,.173,.019]),orientation='horizontal',
                ticks=[-.4,0,.5,1])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=9,length=2)
fig.text(.784,.696,'Shared display range',size=9,weight='bold')
fig.text(.784,.674,'−0.4 to 1.0 covers all scores.\nEach panel fills its frame.\nThe UV scales differ.',size=8.9,va='top',linespacing=1.5)
fig.text(.784,.404,'Valid pixels',weight='bold',size=10)
fig.text(.784,.379,'A     1,048,576  (100%)',size=9)
fig.text(.784,.355,'B        150,816  (57.5%)',size=9)
fig.text(.065,.055,'Feature agreement alone cannot identify ink, text or sheet continuity.',weight='bold',size=10)
fig.text(.065,.031,'CC BY-NC 4.0    •    Vesuvius Challenge, DINOVOL authors and © 2026 Chase Hendrick. Adapted for private research with AI assistance.',size=8.4,color='#47616e')
fig.savefig('examples/field-comparison.png',dpi=155)

