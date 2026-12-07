"""Read lossless NPZ; export raw 16-bit PNG and separate fixed-stretch views."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import design as d


def main():
    p=argparse.ArgumentParser();p.add_argument('--sequence',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gif',action='store_true');args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use a new export directory')
    args.output.mkdir(parents=True);views={};timestamps={}
    for cam in ['A','B']:
        z=np.load(d.ROOT/'data'/args.sequence/'algorithm_input'/f'{cam}.npz')
        raw=z['images'];times=z['timestamps_s'];timestamps[cam]=times
        (args.output/'raw_16bit'/cam).mkdir(parents=True);(args.output/'view_8bit'/cam).mkdir(parents=True)
        views[cam]=[]
        for i,im in enumerate(raw):
            Image.fromarray(im).save(args.output/'raw_16bit'/cam/f'{i:04d}.png')
            view=Image.fromarray(np.clip((im.astype(float)-100)*.5,0,255).astype(np.uint8))
            view.save(args.output/'view_8bit'/cam/f'{i:04d}.png');views[cam].append(view)
        d.c.save_csv(args.output/f'{cam}_timestamps.csv',[dict(frame=i,time_s=float(t)) for i,t in enumerate(times)])
    if args.gif:
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16) if Path('C:/Windows/Fonts/msyh.ttc').exists() else ImageFont.load_default()
        animation=[]
        for i in range(max(len(views['A']),len(views['B']))):
            canvas=Image.new('RGB',(1024,550),'#10202c');draw=ImageDraw.Draw(canvas)
            for side,cam in enumerate(['A','B']):
                if i<len(views[cam]):
                    canvas.paste(views[cam][i],(side*512,38))
                    draw.text((side*512+10,8),f'{cam}  t={timestamps[cam][i]:.3f}s',font=font,fill='white')
            animation.append(canvas)
        animation[0].save(args.output/'preview.gif',save_all=True,append_images=animation[1:],duration=150,loop=0)
    d.c.save_json(args.output/'display_notice.json',dict(sequence=args.sequence,view_rule='clip((raw_DN-100)*0.5,0,255)',
        gif_frame_duration_ms=150,gif_policy='same array indices displayed; timestamps may differ; NOT a real-time player',
        raw='unchanged uint16; original algorithm arrays remain in dataset'))


if __name__=='__main__':main()
