"""Build English-language paper figures from the frozen local dataset release."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / '双星研究数据集_v4'
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.titlesize': 10, 'axes.labelsize': 9,
                     'savefig.bbox': 'tight', 'figure.dpi': 160})


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pipeline():
    fig, ax = plt.subplots(figsize=(11.2, 3.9))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.8); ax.axis('off')
    blue, orange, green, gray = '#1877A8', '#D9822B', '#39825A', '#586575'

    def box(x, y, w, h, title, body, color, fill='#F5F8FA'):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12',
                               linewidth=1.3, edgecolor=color, facecolor=fill)
        ax.add_patch(patch)
        ax.text(x+w/2, y+h*.72, title, ha='center', va='center', weight='bold', color=color, fontsize=9)
        ax.text(x+w/2, y+h*.36, body, ha='center', va='center', color='#253140', fontsize=7.6, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=gray):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,
                                     linewidth=1.15,color=color,connectionstyle='arc3,rad=0'))
    box(.15, 2.25, 2.1, 1.25, 'Camera A input', 'uint16 image sequence\ntimestamps + intrinsics $K$', blue)
    box(.15, .5, 2.1, 1.25, 'Camera B input', 'uint16 image sequence\ntimestamps + intrinsics $K$', orange)
    box(3.05, 2.25, 2.0, 1.25, 'A-side pipeline', 'detect → track\nimage-only descriptors', blue)
    box(3.05, .5, 2.0, 1.25, 'B-side pipeline', 'detect → track\nimage-only descriptors', orange)
    box(6.0, 1.36, 2.25, 1.3, 'Track association', 'cross-camera hypotheses\nwith a reject option', '#6655A0')
    box(9.25, 2.55, 2.45, .85, 'MATCH', 'confirmed association', green, '#F0F8F2')
    box(9.25, 1.42, 2.45, .85, 'CANDIDATE MATCH', 'ranked alternatives', '#A87513', '#FFF9E9')
    box(9.25, .29, 2.45, .85, 'CANNOT DETERMINE', 'abstention / insufficient evidence', '#9B4651', '#FFF2F2')
    arrow(2.25, 2.87, 3.05, 2.87, blue); arrow(2.25, 1.12, 3.05, 1.12, orange)
    arrow(5.05, 2.87, 6.0, 2.2, blue); arrow(5.05, 1.12, 6.0, 1.8, orange)
    for yy, col in [(2.97,green),(1.84,'#A87513'),(.71,'#9B4651')]: arrow(8.25,2.01,9.25,yy,col)
    ax.text(6.0, 4.5, 'Evaluation-only truth: target identity, observer state, attitude, orbit, and visibility',
            ha='center', va='center', fontsize=8, color='#7B3030',
            bbox=dict(boxstyle='round,pad=.35',fc='#FFF4F1',ec='#C98276',lw=.8))
    ax.text(6.0, 4.1, 'Used for labels and scoring; never read by the pose-hidden baseline.',
            ha='center', va='center', fontsize=7.7, color='#7B3030')
    fig.savefig(FIG/'task_protocol.pdf'); fig.savefig(FIG/'task_protocol.png'); plt.close(fig)


def overview():
    manifest = read(DATA/'configs/manifest.json')['sequences']
    profile_order = ['control','wide_baseline','pointing_partial','identity_negative',
                     'asynchronous','projected_crossing','physical_interruption','sensor_stress']
    profile_labels = ['Near-baseline control','Wide baseline / roll','Pointing / partial FOV',
                      'Disjoint identities','Asynchronous windows','Projected crossing',
                      'Earth interruption','Sensor stress']
    by_profile = {p:[x for x in manifest if x['profile']==p] for p in profile_order}
    counts = [len(by_profile[p]) for p in profile_order]
    targets = [int(x['metrics']['target_count']) for x in manifest]
    tvals, tcounts = np.unique(targets, return_counts=True)
    fig, axes = plt.subplots(1,3,figsize=(12.2,3.25),gridspec_kw={'width_ratios':[1.25,.8,1.25]})
    ax=axes[0]; y=np.arange(8)
    ax.barh(y,counts,color=['#327DA8','#DB8C55','#438E9F','#9A719A','#6E8C58','#AE7754','#657C9C','#99834A'])
    ax.set_yticks(y,profile_labels);ax.invert_yaxis();ax.set_xlim(0,58);ax.set_xlabel('Sequence pairs')
    ax.set_title('Balanced scenario coverage')
    for yi,c in zip(y,counts):ax.text(c+1,yi,str(c),va='center',fontsize=8)
    ax.grid(axis='x',alpha=.2)
    ax=axes[1];ax.bar(tvals.astype(str),tcounts,color='#4E91B5');ax.set_xlabel('Targets per pair');ax.set_ylabel('Sequence pairs');ax.set_title('Target-count distribution');ax.grid(axis='y',alpha=.2)
    for x,c in zip(tvals,tcounts):ax.text(str(x),c+2,str(c),ha='center',fontsize=8)
    event_names=['Async shared','Designed crossings','Disjoint-ID pairs','Earth-clear recovery','Sunlit recovery','FOV recovery']
    event_vals=[50,50,50,25,44,55]
    ax=axes[2];yy=np.arange(len(event_names));ax.barh(yy,event_vals,color='#648F72');ax.set_yticks(yy,event_names);ax.invert_yaxis();ax.set_xlim(0,62);ax.set_xlabel('Verified sequence pairs');ax.set_title('Measured event coverage');ax.grid(axis='x',alpha=.2)
    for yi,c in zip(yy,event_vals):ax.text(c+1,yi,str(c),va='center',fontsize=8)
    fig.suptitle('TwinSatAssoc research release: 400 paired sequences from 50 orbit families',y=1.04,fontsize=12,weight='bold')
    fig.tight_layout();fig.savefig(FIG/'dataset_overview.pdf');fig.savefig(FIG/'dataset_overview.png');plt.close(fig)


def examples():
    ids=['S0369','S0101','S0332','S0002']
    labels=['Near-baseline control','Wide baseline and roll','Projected crossing','No shared visible identity']
    fig, axes=plt.subplots(4,2,figsize=(7.2,11.2))
    cmap=plt.get_cmap('tab20')
    for row,(sid,title) in enumerate(zip(ids,labels)):
        folder=DATA/'data'/sid/'visualization'
        scene=read(folder/'scene.json')
        for col,cam in enumerate(['A','B']):
            ax=axes[row,col]
            img=np.array(Image.open(folder/f'frame_{cam}.png'))
            ax.imshow(img,cmap='gray',vmin=0,vmax=255,interpolation='nearest',origin='upper')
            c=scene['camera'][cam]
            visible=np.asarray(c['visible'],dtype=bool)
            uv=np.asarray(c['uv'],dtype=float)
            inds=np.flatnonzero(visible)
            for j in inds:
                u,v=uv[j]
                ax.scatter([u],[v],s=31,facecolors='none',edgecolors=[cmap(j%20)],linewidths=1.0)
                angle=(j*137.5)%360
                dx=12*np.cos(np.deg2rad(angle));dy=12*np.sin(np.deg2rad(angle))
                ax.annotate(str(j+1),(u,v),xytext=(dx,dy),textcoords='offset points',
                            ha='center',va='center',color='white',fontsize=5.5,
                            arrowprops=dict(arrowstyle='-',color=cmap(j%20),lw=.45),
                        bbox=dict(boxstyle='round,pad=.08',fc='#18212A',ec='none',alpha=.75))
            if len(inds):
                margin=32
                ax.set_xlim(max(-.5,float(uv[inds,0].min()-margin)),min(511.5,float(uv[inds,0].max()+margin)))
                ax.set_ylim(min(511.5,float(uv[inds,1].max()+margin)),max(-.5,float(uv[inds,1].min()-margin)))
            else: ax.set_xlim(-.5,511.5);ax.set_ylim(511.5,-.5)
            ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(f'{title} — camera {cam}',loc='left',fontsize=8.1)
            if col==0: ax.set_ylabel(sid,rotation=0,labelpad=25,fontsize=8,weight='bold')
    fig.suptitle('Fixed-stretch input frames with evaluation-only identity overlays',y=.995,fontsize=11,weight='bold')
    fig.text(.5,.004,'Images are algorithm inputs; colored circles and numbers are added only for visualization.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.015,1,.985],h_pad=1.1)
    fig.savefig(FIG/'image_examples.pdf');fig.savefig(FIG/'image_examples.png');plt.close(fig)


def projected_tracks():
    sid='S0332'; folder=DATA/'data'/sid/'evaluation_only'
    entry=next(x for x in read(DATA/'configs/manifest.json')['sequences'] if x['sequence_id']==sid)
    pair=entry['metrics']['crossing_separate_merge_separate'][0]
    ids=[int(pair[1])-1,int(pair[2])-1]
    truth={cam:np.load(folder/f'{cam}_truth.npz',allow_pickle=False) for cam in ['A','B']}
    fig=plt.figure(figsize=(9.6,6.1))
    grid=fig.add_gridspec(2,2,height_ratios=[1, .72],hspace=.34,wspace=.28)
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])]
    colors=plt.get_cmap('tab20')
    for ax,cam in zip(axes,['A','B']):
        z=truth[cam]; valid=np.asarray(z['visible_geometry'],dtype=bool)
        uv=z['uv_px'];ts=z['time_s']
        for j in range(uv.shape[1]):
            ix=np.flatnonzero(valid[:,j])
            if len(ix)<2:continue
            focus=j in ids
            color={ids[0]:'#145B9A',ids[1]:'#D56A22'}.get(j,colors(j%20))
            style='-' if j==ids[0] else '--' if j==ids[1] else '-'
            ax.plot(uv[ix,j,0],uv[ix,j,1],style,lw=2.1 if focus else .45,
                    alpha=.95 if focus else .16,color=color)
            ax.scatter(uv[ix[::5],j,0],uv[ix[::5],j,1],s=9 if focus else 3,
                       color=color,alpha=.95 if focus else .2)
        xx=uv[valid]
        if len(xx):
            pad=18
            ax.set_xlim(max(0,float(xx[:,0].min()-pad)),min(512,float(xx[:,0].max()+pad)))
            ax.set_ylim(min(512,float(xx[:,1].max()+pad)),max(0,float(xx[:,1].min()-pad)))
        ax.set_aspect('equal','box');ax.set_xlabel('u (pixel)');ax.set_ylabel('v (pixel)')
        ax.set_title(f'Camera {cam}: ground-truth projected tracks')
        ax.grid(alpha=.18)
    for j,color,label,style in [(ids[0],'#145B9A',f'Target {ids[0]+1}','-'),(ids[1],'#D56A22',f'Target {ids[1]+1}','--')]:
        axes[0].plot([],[],style,color=color,lw=2,label=label)
    axes[0].legend(loc='best',fontsize=7,framealpha=.9)
    ax=fig.add_subplot(grid[1,:]);z=truth['A'];times=z['time_s'];uv=z['uv_px']
    separation=np.linalg.norm(uv[:,ids[0]]-uv[:,ids[1]],axis=1)
    ax.plot(times,separation,color='#42566D',lw=1.4)
    ax.axhline(2.355*.9,color='#A34545',lw=1,ls=':',label='one PSF FWHM')
    ax.axvline(60,color='#555555',lw=.9,ls='--',label='designed crossing epoch')
    ax.set_xlabel('Time from synthetic epoch (s)');ax.set_ylabel('A-image separation (pixel)')
    ax.set_title('Separation of the designed target pair in camera A')
    ax.grid(alpha=.2);ax.legend(loc='upper right',fontsize=7)
    fig.suptitle(f'Projected crossing example ({sid}; targets {ids[0]+1} and {ids[1]+1})',fontsize=11,weight='bold')
    fig.text(.5,.005,'Highlighted trajectories form a verified separate–merge–separate event in A. Projection overlap is not a physical collision.',ha='center',fontsize=8)
    fig.savefig(FIG/'projected_tracks.pdf');fig.savefig(FIG/'projected_tracks.png');plt.close(fig)


if __name__=='__main__':
    overview();pipeline();examples();projected_tracks()
    print('Built paper figures from',DATA)
